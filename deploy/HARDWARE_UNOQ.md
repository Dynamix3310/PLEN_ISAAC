# PLEN 實機硬體規劃（替代方案）：Arduino UNO Q 單板

本文是 `deploy/HARDWARE_ESP32.md`（Pi 5 + ESP32 雙板）的**替代方案**：用一片 **Arduino UNO Q**
同時扮演「思考端」與「即時端」。兩份文件的架構分工完全相同，差別只在硬體載體，因此本文只寫
**與 ESP32 版不同之處**；凡是沒提到的（電源鐵律、關節對照表、標定順序、封包語義、EMA 與背隙的
分界）一律**以 `HARDWARE_ESP32.md` 為準，直接照抄**。

搭配文件：`deploy/plen_champion/README.md`、`deploy/plen_champion/pi5_run.py`。

> 狀態（2026-07-21）：**T1–T5 全部跑完，方案判定可行。** 測試包在 `deploy/unoq_bringup/`。
> 兩個條件：橋接鮑率必須改成 1 Mbaud（第 3.1 節），控制環必須改成管線化（第 3.2／3.3 節）。
> 唯一未解的是 I2C 通到哪顆腦（第 2.1 節），要接一顆真裝置才能定案。

## 板子實測值（T1，2026-07-21）

| 項目 | 實測 |
|---|---|
| 架構 / 系統 | `aarch64`，Debian 13 (trixie)，glibc 2.41，Python 3.13.5 |
| CPU | Kryo-V2 ×4，max 2016 MHz，**`asimdhp` 不存在** |
| 記憶體 | 3.7 GB（4 GB 版）+ 1.9 GB swap |
| 溫度（閒置） | 各 zone 約 38–40 °C，看 `cpuss0-thermal` / `cpuss1-thermal` |
| I2C | 三組可見，但 T5 判定：`i2c-0` 空（唯一候選）、`i2c-1` 全是 `UU`（核心占用的內部匯流排）、`i2c-2` 是 `anx7625-aux` 顯示橋接（對所有位址都 ACK，**不是裝置匯流排**） |
| GPIO | `/dev/gpiochip0..2` |
| MCU 連結 | **沒有** `ttyACM/ttyUSB`；有 `rpmsg_ctrl0..2` 與 `/dev/ttyHS1`（見第 3 節） |

`asimdhp` 不存在，**確認第 1 節的判斷正確：用 `policy_fp32.onnx`**。

---

## 0. 為什麼考慮 UNO Q

UNO Q 是雙腦板，剛好對上本專案既有的「Linux 想、MCU 動」分工：

| 角色 | ESP32 版 | UNO Q 版 |
|---|---|---|
| 思考端 | Raspberry Pi 5（Cortex-A76 ×4 @2.4 GHz） | Qualcomm Dragonwing QRB2210（Cortex-A53 ×4 @2.0 GHz），Debian arm64 |
| 即時端 | ESP32 NodeMCU（Xtensa @240 MHz） | STM32U585（Cortex-M33 @160 MHz） |
| 兩端連線 | 外接 UART／USB 線 | **板內橋接**，不必佈線 |
| 板數 | 2 片 + 對接線 | 1 片 |
| 記憶體 | Pi 5 4 GB | 2 GB 或 4 GB LPDDR4（**買 4 GB**） |

好處是少一組接線、少一組電源、少一個機構固定點；代價見第 6 節。

---

## 1. 推論效能夠不夠

**夠。已在板上實測（T2／T3，2026-07-21），不再是估算。**

| 變體 | 檔案大小 | 板上 p95（4 執行緒） | 對比 x86 | 動作最大誤差（報告值） |
|---|---|---|---|---|
| **fp32** | 624 KB | **1.909 ms** | 12.4× 慢 | 0（基準） |
| fp16 | 323 KB | 2.389 ms | 16.2× 慢 | 0.013° |
| int8_dynamic | 203 KB | 4.148 ms | 7.3× 慢 | 0.55° |
| int8_static | 219 KB | 1.499 ms | 19.4× 慢 | 0.55° |

**用 `policy_fp32.onnx`。** int8_static 雖然最快，省下的 0.4 ms 換不到 0.55° 的關節角誤差；
fp16 反而比 fp32 慢，正好印證 `asimdhp` 不存在（沒有原生 fp16 算術）。

T3 的 5 分鐘持續負載（30000 步，threads=2，假感測器）：

| 指標 | 實測 | 判定 |
|---|---|---|
| 推論 | mean 2.450 / p95 2.521 / max 3.739 ms | — |
| 整圈 | mean 2.896 / p95 2.976 / **max 7.295** ms | 預算 10 ms |
| 超時 | **0 / 30000** | 通過 |
| 溫度 | 40 → 48 °C 後持平（`cpuss0/1-thermal`） | 通過，**不需要散熱片** |
| 頻率 | 四核全程 2016 MHz = 100% | **完全沒有降頻** |

剩餘預算：p95 之下還有 **~7 ms** 給感測讀取與橋接往返。但注意 **max 7.295 ms** 那個尖峰——
那還是在完全沒有橋接負載的情況下量到的，只剩 2.7 ms。真實迴圈接上橋接後若尾端變長，
對策是給控制行程即時排程優先權（`chrt -f`），而不是縮短週期。

**選 `policy_fp32.onnx`，不要選 fp16。** 理由與 Pi 4B 相同：原生 fp16 算術是 ARMv8.2 的
FEAT_FP16，**Cortex-A53 沒有**，fp16 模型只會退化成軟體轉換，不會變快。int8 更不用考慮——上表
顯示它同時更慢（4 倍）且更不準（0.55°）。

安裝：64-bit Debian 上 `pip3 install onnxruntime numpy` 即可（arm64 有官方 wheel）。
`pi5_run.py --threads` 建議設 2，與 Pi 5 相同。

---

## 2. 與 ESP32 版的接線差異

### 2.1 I2C 只有一組 → 可能要加 TCA9548A（**先別買，T5 尚未結論**）

> T5 實測：Linux 側只有 `i2c-0` 是空的可用匯流排，但**空的掃描證明不了它通到 header 腳位**。
> 而且規劃裡 IMU 掛在 MCU 側，header I2C 究竟歸 Linux 還是 STM32 也還沒驗。
> **要接一顆真裝置（PCA9685 0x40 或 MPU6050 0x68）掃到才算數。** 在那之前不要下單 TCA9548A。

以下是「若真的只有一組」時的作法。ESP32 版靠兩組獨立 I2C 匯流排掛 3 顆 MPU6050（0x68 / 0x68 + 0x69）；
UNO Q 對外只有 UNO 標準頭那一組 SDA/SCL（與 Qwiic 同一條）。而 MPU6050 只有 AD0 高／低兩個
位址，**單一匯流排掛不下三顆**。

解法：加一片 **TCA9548A 8 通道 I2C 多工器**。

```
STM32 I2C ──┬── PCA9685 (0x40)          ← 位址不衝突，掛在主線上
            └── TCA9548A (0x70)
                   ├── CH0 ── 軀幹 MPU6050 (0x68)
                   ├── CH1 ── 左足 MPU6050 (0x68)
                   └── CH2 ── 右足 MPU6050 (0x68)
```

三顆 IMU 因此可以都用預設位址 0x68，**不必再改右腳模組的 AD0 焊點**。代價是每次讀 IMU 前要先
寫一個位元組切通道；每輪三次切換，在 400 kHz I2C 上約 0.1 ms，可忽略。

採購清單相對 ESP32 版：**加** TCA9548A ×1，**移除** ESP32 NodeMCU ×1 與 Raspberry Pi 5 ×1
（含其 5V/5A 電源與 microSD），**新增** Arduino UNO Q（4 GB 版）×1。其餘零件完全一樣。

### 2.2 ADC 比 ESP32 好

STM32U585 的 ADC 是 14-bit、有真正的 VREF，**沒有 ESP32 那條彎曲的非線性曲線**。

但**分壓器照留、多點分段標定照做**：分壓值仍然超出 3.3 V 量程需要衰減，而電位器內阻造成的偏差
與機構零點誤差跟 ADC 好壞無關，仍要靠標定吸收。`HARDWARE_ESP32.md` 第 7 節第 6 步原樣執行。

mux 通道 12（監測舵機 5 V 電源軌）**一樣不能省**——它修正的是電源壓降造成的電位器擺幅漂移，
與 ADC 品質無關。

### 2.3 腳位

需求約 8 支，UNO 標準頭放得下：

| 用途 | 數量 |
|---|---|
| I2C（SDA/SCL）→ PCA9685 + TCA9548A | 2 |
| CD74HC4067 選道線 S0–S3 | 4 |
| mux SIG（經分壓）→ 類比輸入 | 1 |
| PCA9685 的 OE（緊急關閉） | 1 |

CD74HC4067 的 EN 接地、VCC 接 3.3 V，與 ESP32 版相同。

---

## 3. 兩端分工與通訊

**分工完全照 `HARDWARE_ESP32.md` 第 4 節**，把「ESP32」讀成「STM32U585」、「Pi 5」讀成
「QRB2210 Linux 側」即可。特別是那兩個容易搞錯的重點依然成立：

- **EMA 命令鏈（α=0.6，10 子步）要在 MCU 上重現；背隙與轉速限幅不可以重現**（實機舵機自己會做）。
- **MCU 回傳絕對關節角**，減去預設姿態由 Linux 側的 `pi5_run.py` 負責。

通訊層是唯一的差異——但它不是想像中的「板內高速通道」。

### 3.1 橋接的真實樣貌（查證後修正，這是本方案最大的風險）

RouterBridge **不是共享記憶體、不是 rpmsg，是一條實體 UART**：

```
Python (App Lab)  --Unix socket /var/run/arduino-router.sock-->  arduino-router (Go, systemd)
                  --/dev/ttyHS1 @ 115200 baud (MessagePack-RPC)-->  STM32 LPUART1 (Serial2)
```

**預設鮑率就是 115200。** `HARDWARE_ESP32.md` 第 5 節當初明文拒絕的那個數字：

> 上行一幀 90 bytes、100 Hz 就是 9 kB/s，115200 只有 11.5 kB/s，餘裕太薄。

加上下行 30 bytes 就是 12 kB/s，**已經超過 115200 的 11.5 kB/s 上限**；再加 MessagePack 的
型別標頭與 RPC 的方法名字串，只會更糟。**以預設設定跑 100 Hz 全酬載，物理上不可能。**

### T4 實測（2026-07-21，預設 115200）

| 指標 | 實測 |
|---|---|
| 往返 | mean 15.361 / p50 15.119 / p95 16.159 / max 19.606 ms |
| 成功 | 2944 / 6000（**失敗 3056**） |
| seq 錯亂 | 0 |
| 判定 | **FAIL**（目標 p95 < 2 ms） |

**失敗形態證實是頻寬撞牆，不是延遲抖動**：序號從未錯亂（協定沒問題），但要求 100 Hz 只跑得出
約 49 Hz，多的呼叫全部逾時。15 ms 的往返時間也對得上每次交換約 90 bytes 的 MessagePack 酬載
在 11.5 kB/s 上的傳輸時間——只是實測比純傳輸時間又多了約一倍，**代表除了頻寬還有一塊固定開銷**
（Go router 轉送、Unix socket、排程）。這一點很重要：**若固定開銷占一半，把鮑率拉高 8.7 倍不會
讓往返時間變成 1/8.7。** 下一步提高鮑率重測，就是要把這兩塊分開。

三條出路，依偏好排序：

1. **提高鮑率。** 兩邊都要改，缺一邊就完全不通：
   - Linux：`sudo systemctl edit arduino-router` 加 drop-in，`ExecStart=` 先清空再重寫整行
     （**`--after-ready` 那段 gpioset 一定要照抄，它負責放開 MCU**），然後
     `sudo systemctl daemon-reload && sudo systemctl restart arduino-router`。
   - MCU：`Bridge.begin(1000000)`。函式簽名是
     `bool begin(unsigned long baud = DEFAULT_SERIAL_BAUD)`，`DEFAULT_SERIAL_BAUD` 就是 115200。

   風險：MCU 側是 **LPUART1**，能不能跑到 1 Mbaud 取決於它的時脈來源；不通就往下試
   460800 / 230400。燒錄走 SWD（OpenOCD + gpiod），**與橋接無關，所以改壞了永遠燒得回去**。
2. **降低酬載。** 12 個 int16 的關節速其實可以在 Linux 側用位置差分算（ESP32 版把它放在 MCU 只是
   分工選擇）；三顆 IMU 若確定用不到那麼高的更新率，可以降頻回傳。省下約 24–36 bytes。
3. **繞過 router，自己開一條 UART。** 官方明說 `/dev/ttyHS1` 與 MCU 的 `Serial1` 被 router 保留，
   自己開會弄壞 Bridge；要走這條就得改用另一組 UART 腳，等於放棄 App Lab 的整合，
   `t4_pingpong_host.py` 那個序列版備案就是為此保留的。

### 3.2 T4 定案實測（2026-07-21，1 Mbaud，零失敗）

改成 1 Mbaud 後三段量測，各 20 秒 @ 100 Hz，**全部 0 失敗、0 序號錯亂**：

| Phase | 內容 | mean | p95 | 結果 |
|---|---|---|---|---|
| 1 | 真實酬載往返（12 down / 43 up） | 5.613 | **5.962 ms** | 2000/2000 |
| 2 | 同樣呼叫、酬載近乎空 | 2.569 | **3.042 ms** | 2000/2000 |
| 3 | **單向 push，MCU 端計數** | — | **0.219 ms** | **2000 送 / 2000 到 / 遺失 0%** |

拆解：**固定開銷約 3.0 ms，酬載成本約 2.9 ms**，幾乎各半（程式印的
「overhead-dominated」是門檻擦邊誤判，實際是五五波）。酬載那 2.9 ms 裡只有 0.9 ms 是 1 Mbaud
的傳輸時間，其餘是 M33 與 Go 兩邊的 MessagePack 編解碼。

**關鍵發現是 phase 3：單向 push 的送出成本只有 0.219 ms，而且 100 Hz 連續兩千筆一筆不掉。**

### 3.3 因此架構改成管線化（本方案的定案）

阻塞式往返（phase 1）雖然也塞得進預算——5.96 + 推論 2.5 = 8.5 ms / 10 ms——但那把兩顆處理器
串成一條線：MPU 等 MCU、MCU 等 MPU，只剩 1.5 ms 餘裕。改成兩個方向各自單向推送：

```
MCU  每 10 ms  --notify 感測幀-->  Python
Python  推論後  --notify 目標角-->  MCU
```

每個週期 MPU 只花「推論 2.5 ms + 送出 0.2 ms ≈ 2.7 ms」，餘裕從 1.5 ms 變成 7 ms，
而且 MCU 用自己的時鐘跑 100 Hz，不再被 Linux 的排程抖動牽著走。

**代價是控制路徑多一個週期（10 ms）的延遲**，模擬裡並沒有這一項。這不是可以揮手帶過的細節：
**落地前要在 Isaac 裡把動作延遲一步再訓/驗一次**，確認步態撐得住。這件事很便宜，值得先做。

（若延遲驗證不過，退路是 phase 1 的阻塞式往返，8.5 ms 也還在預算內，只是餘裕薄。）

封包的**欄位與語義原樣沿用** `HARDWARE_ESP32.md` 第 5 節的上行 90 bytes / 下行 30 bytes 定義
（走 RPC 時 MessagePack 自己有完整性檢查，CRC16 可省；但序號一定要留，它是掉幀偵測器）。

**一個踩過的坑，正式韌體務必避開**：MessagePack 依「數值大小」決定編碼（0–127 是
positive fixint，128–255 才是 uint8）。把 RPC 參數宣告成 `uint8_t` 會讓 seq < 128 的呼叫全部被
拒（`Wrong type parameter in position: 0`）——**橋接參數一律用 `int32_t`，不要讓合法範圍取決於
數值本身**。

**看門狗照舊，而且更重要**：MCU 若 50 ms 內沒收到合法下行封包，立刻拉高 PCA9685 的 OE 讓舵機
鬆弛。Linux 側程式當掉時，這是唯一防止舵機堵轉燒毀的機制。

---

## 4. 電源

**`HARDWARE_ESP32.md` 第 3 節的三條鐵律完全不變**：舵機電源與運算電源分開、只在電源負極一點
共地、PCA9685 的 VCC 接 3.3 V／V+ 接 5 V。主開關 + 10 A 保險絲照裝。

UNO Q 特有的一點：**它主要靠 USB-C 供電，不像經典 UNO 有 barrel jack / VIN 的容錯**。因此

- 舵機那組 5 V/10 A **絕對不要**反灌進板子，只共地；
- 板子用獨立的 USB-C 供應器（電流規格上板前先查官方文件，見第 6 節）；
- 移動測試時若要用電池，需要一顆能穩定輸出 USB-C 的模組，不能直接接 2S 鋰電。

---

## 5. 程式要改的部分

相對 `HARDWARE_ESP32.md` 第 9 節的三份程式：

1. **MCU 韌體**：從 Arduino IDE 的 ESP32 sketch 改成 UNO Q 的 STM32 sketch。邏輯一模一樣，只有
   三處要改：I2C 讀 IMU 前先切 TCA9548A 通道、ADC 呼叫換成 STM32 的 API、序列傳輸換成板內橋接。
2. **Linux 側 IO 類別**：`SerialRobotIO` 改成 `BridgeRobotIO`，一樣實作 `pi5_run.py` 的 `RobotIO`
   介面（`read_sensors()` / `write_joint_commands()`）。**`pi5_run.py` 本體不必動**——這正是當初
   把硬體邊界收斂成 `RobotIO` 的用意。
3. **標定工具**：完全不變。

---

## 6. 上板前必須先驗的三件事

**買齊所有零件之前先做這三步。** 任何一步過不了，就回頭走 Pi 5 + ESP32 方案（那條路的零件與
接線已經完整規劃，沒有未知數）。

1. **軟體堆疊**：Debian 13 是 PEP 668 的 externally-managed 環境，**`pip3 install` 會被擋，要開
   venv**。Python 3.13.5 + glibc 2.41 對得上 onnxruntime 1.27.0 的
   `cp313-manylinux_2_28_aarch64` wheel，理論上直接裝得起來。裝好跑
   `python3 pi5_run.py --dry-run --duration 20 --model policy_fp32.onnx`，確認每步耗時。
2. **橋接延遲與頻寬**：見第 3.1 節——**這不再是「未知數」而是「已知問題」**。預設 115200 baud
   撐不住 100 Hz 全酬載，要先改鮑率再用 T4 量。目標 p95 < 2 ms。
3. **供電規格**：查官方文件確認板子的供電需求與是否有 USB-C 以外的輸入。這決定機體上要不要
   多帶一顆 USB-C 供電模組。

另外，UNO Q 是 2025 年底才出的新板，生態與文件都還年輕；遇到問題時可參考的社群資料遠少於
Raspberry Pi 與 ESP32。這是選它要一併接受的成本。

---

## 7. 兩案對照總結

| | Pi 5 + ESP32 | UNO Q |
|---|---|---|
| 規劃成熟度 | 完整、零未知數 | 三個待驗項 |
| 板數 / 接線 | 2 片 + 對接線 + 2 組電源 | 1 片 + 1 組電源 |
| I2C | 雙匯流排，直接掛 3 顆 IMU | 單匯流排，**需 TCA9548A** |
| ADC | ESP32 12-bit 非線性 | STM32 14-bit，較乾淨 |
| 模型 | `policy_fp16.onnx`（A76 有原生 fp16） | **`policy_fp32.onnx`**（A53 沒有） |
| 生態 | 成熟 | 新 |

結論（2026-07-21 實測後）：**可行，採用 UNO Q。** 三個原本的待驗項全部通過或已有對策——
運算端有 3–4 倍餘裕且不需散熱片、橋接改 1 Mbaud + 管線化後 MPU 每週期只花 2.7 ms、
供電規格照第 4 節處理。剩下唯一要實體驗證的是 I2C 通到哪顆腦（第 2.1 節）。
