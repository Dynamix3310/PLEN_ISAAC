# Arduino UNO Q bring-up 測試包

驗證 `deploy/HARDWARE_UNOQ.md` 第 6 節那三個待驗項，把「紙上規劃」變成「有數字的決策」。

**這五項測試完全不需要舵機、不需要機體、不需要焊任何東西。** 只要一片 UNO Q 與一條 USB-C 線。
沒有任何一步會輸出 PWM。

## 執行順序

| # | 檔案 | 需要 | 時間 | 回答什麼問題 |
|---|---|---|---|---|
| T1 | `t1_sysinfo.sh` | 只要板子 | 10 秒 | 是 aarch64 嗎？幾 GB？有沒有原生 fp16？序列裝置與 I2C 匯流排長什麼樣？ |
| T2 | `t2_bench.py` | + `pip3 install onnxruntime numpy` | 2 分鐘 | onnxruntime 裝得起來嗎？推論多快？哪個變體該用？ |
| T3 | `t3_soak.py` | 同上 | 5–15 分鐘 | 100 Hz 控制環撐得住嗎？會不會熱降頻？ |
| T4 | `t4_bridge_app/`（App Lab App） | 在 App Lab 建 App | 5 分鐘 | **板內橋接延遲**——本方案唯一真正的未知數 |
| T5 | `t5_i2c_scan.sh` | + `sudo apt install i2c-tools` | 1 分鐘 | 真的只有一組 I2C 嗎？（決定要不要買 TCA9548A） |

T1→T3 是純軟體（SSH 就好），先做完。T4 要在 App Lab 建 App。T5 決定採購。

## 準備：檔案怎麼進板子

**兩條路，別混用：**

| 測試 | 路徑 | 為什麼 |
|---|---|---|
| T1 / T2 / T3 / T5 | **SSH + scp**，一般 Linux 程式 | 只跑在 Linux 側，不需要 MCU，也不需要 App Lab 的容器環境 |
| T4 | **包成 App Lab 的 App** | 它要量的就是 MPU↔MCU 的 RouterBridge RPC，非得走 App 不可 |

### A. T1/T2/T3/T5 — SSH 丟過去就好

App Lab **不會**把檔案複製到本機，它是直接編輯板子上的檔案；而這四項測試根本不是 App，用 scp 最
直接。板子的 Linux 使用者是 `arduino`：

```bash
# 在開發機。<board> 用板子 IP，或首次設定時取的名字（mDNS，例如 unoq.local）
rsync -av deploy/ arduino@<board>:~/plen_deploy/

# 進板子
ssh arduino@<board>
cd ~/plen_deploy/unoq_bringup
bash t1_sysinfo.sh | tee t1_sysinfo.txt
```

`plen_champion/` 裡的 `.onnx` 與 `deploy_ref.npz` 是 T2/T3 的輸入，**整個 `deploy/` 一起複製**，
不能只複製 `unoq_bringup/`。

T2 的 `pip3 install onnxruntime numpy` 裝在**一般使用者環境**（SSH 進去那個），跟 App Lab 給 App
用的容器環境是兩回事。這正是我們要的：現在量的是這顆 CPU 的推論能力，不是 App Lab 的包裝。

### B. T4 — 建成 App Lab 的 App

**在 App Lab 裡先 `My Apps` → `Create new app`，取名 `plen_t4_bridge`**，讓它自己產生正確的
`sketch.yaml`／FQBN，然後把本目錄 `t4_bridge_app/` 的內容貼進去（或 scp 覆蓋）：

```
t4_bridge_app/
├── app.yaml                 # name / description / icon
├── python/
│   ├── main.py              # MPU 側：100 Hz 呼叫 plen_pingpong，統計往返時間
│   └── requirements.txt
└── sketch/
    └── sketch.ino           # MCU 側：Bridge.provide("plen_pingpong", ...)
```

App 的實際位置**兩種說法都出現過**（`~/ArduinoApps/` 與 `/home/arduino/arduino_apps/`），
上板子 `ls ~` 確認一下再 scp：

```bash
ssh arduino@<board> ls ~
rsync -av deploy/unoq_bringup/t4_bridge_app/ arduino@<board>:~/ArduinoApps/plen_t4_bridge/
```

跑法二選一：

- **App Lab 介面**：按右上角 `Run`，輸出看 log 面板；按 `Stop` 停。
- **命令列**（SSH 進板子）：

```bash
arduino-app-cli app start ~/ArduinoApps/plen_t4_bridge
arduino-app-cli app logs  ~/ArduinoApps/plen_t4_bridge
arduino-app-cli app stop  ~/ArduinoApps/plen_t4_bridge
```

Sketch 是**載進 MCU 的 RAM，不是燒進 flash**；Python 則是 Linux 上的獨立行程。所以按 Run 就等於
同時部署兩顆腦，不必分開燒錄。

## 各項測試

### T1 — 板子到底是什麼

```bash
bash t1_sysinfo.sh | tee t1_sysinfo.txt
```

看三個地方：`uname -m` 必須是 `aarch64`（若是 `armv7l` 就到此為止，onnxruntime 沒有 32-bit ARM
wheel）；`MemTotal` 告訴你是 2 GB 還 4 GB 版；`asimdhp` 這個 CPU flag 有沒有出現——**沒有就代表
沒有原生 fp16 算術，確認 `policy_fp32.onnx` 是正確選擇**（Cortex-A53 預期沒有）。

順便記下閒置溫度與序列裝置清單，T3 與 T4 會用到。

### T2 — onnxruntime 裝得起來嗎、多快

```bash
pip3 install onnxruntime numpy
python3 t2_bench.py | tee t2_bench.txt
```

四個變體全跑，1/2/4 執行緒各測，並**與開發機（x86）的 `quantization_report.json` 逐項對照**，直接
印出「慢幾倍」。

通過標準：最快變體的 p95 < 3 ms（控制週期 10 ms 的 30%）。

兩個判讀注意事項：

- **err 欄位只能用來排序，不能拿去跟 `quantization_report.json` 的度數對照。** 這裡用的是單一
  合成觀測，報告用的是真實 rollout 觀測，量化誤差本來就跟輸入分布有關。開發機上跑同一支腳本，
  int8_static 是 3.98°，報告是 0.55°——兩個都對，只是輸入不同。
- **int8_static 可能會在速度上勝出**（開發機上就是 0.085 ms，比 fp32 快一倍）。**不要因此改用
  它**：報告裡它的誤差是 0.55°，那是關節角，對步態太粗。速度已經有 60 倍餘裕，沒有理由拿精度換。

### T3 — 撐得住持續負載嗎

```bash
python3 t3_soak.py --minutes 5 | tee t3_soak.txt      # 先 5 分鐘，過了再跑 15 分鐘
```

跑真正的控制環（`pi5_run.py --dry-run`，感測器是假的，不寫任何硬體），同時每秒取樣 thermal zone
與 CPU 頻率。無風扇的 Qualcomm 板子，意外都出在這裡。

通過標準：`overruns 0/N`、後半段頻率不低於最大值的 80%、溫度會持平而不是一路爬。降頻的解法是
**加散熱片，不是改程式**；加完要重跑 T2（熱機狀態）拿真實預算。

### T4 — 橋接延遲（最關鍵）

**用 `t4_bridge_app/`**（App Lab App，走 RouterBridge RPC）。建法與跑法見上面「準備 B」。

MCU 提供一個 RPC 方法 `plen_pingpong`，Linux 側以 100 Hz 呼叫 60 秒。刻意用**真實酬載大小**：
下行 seq + 12 個關節目標，上行 seq + 12 關節角 + 12 關節速 + 3 顆 IMU（43 個 int16）。
1-byte ping 會給出好看但沒用的數字。

判讀：

| p95 往返 | 結論 |
|---|---|
| < 2 ms | 通過，單板方案成立 |
| 2–5 ms | 可用，但要拿這個數字重算第 5 節的時間預算 |
| > 5 ms | 不划算，回頭走 Pi 5 + ESP32 |

**failed 與 seq-mismatch 必須是 0。** 桌上沒有電氣雜訊還掉呼叫，就是要先查清楚的問題。

若橋接**拒收這個大小的酬載**，那本身就是硬結果：協定得拆成多次呼叫，時間預算要重算——把錯誤
訊息記下來，不要默默改小酬載再說「通過」。

三個已知的不確定點（我沒有實機驗證過，以板上實況為準，`main.py` 與 `sketch.ino` 的註解都標了）：
- Python 端 `Bridge.call()` 是直接回傳值還是回傳 future 物件——`_result()` 兩種都吃。
- sketch 的 `loop()` 需不需要 `Bridge.update()`——編不過就刪，編得過但收不到呼叫就是必要。
- `std::vector<int16_t>` 參數綁不綁得起來——綁不起來就只傳 `seq`，但要記錄下來。

> `t4_pingpong_host.py` 與 `t4_pingpong_mcu/` 是**序列埠版備案**，保留給「App Lab 的橋接不可用或
> 太慢，改用板上原生序列裝置」的情況。封包格式是 `HARDWARE_ESP32.md` 第 5 節的 30/90 bytes
> 含 CRC-16/CCITT，統計輸出與 App 版相同格式，可直接比較。

### T5 — I2C 到底幾組

```bash
sudo apt install i2c-tools
sudo bash t5_i2c_scan.sh | tee t5_i2c.txt
```

**下單買 TCA9548A 之前先跑這個。** 若 Linux 側看得到兩組可用的 header I2C，就能照 ESP32 版的
雙匯流排接法，省下多工器。若真的只有一組，TCA9548A 就是必買。

沒有 `/dev/i2c-*` 也是有效結果：代表 header I2C 掛在 STM32 而不是 Linux——這正是規劃假設的分工
（MCU 管即時 IO），改用 MCU sketch 掃描即可。

## 實測結果（2026-07-21，全部跑完）

| 測試 | 結果 |
|---|---|
| T1 | aarch64 / Debian 13 / Python 3.13.5 / 4 GB / Kryo-V2 ×4 @2016 MHz，**無 `asimdhp`** |
| T2 | `policy_fp32.onnx` p95 **1.909 ms**（4 執行緒），比 x86 慢 12.4× |
| T3 | **0/30000 超時**，整圈 p95 2.976 ms，四核全程 2016 MHz **無降頻**，48 °C 持平 |
| T4 | 1 Mbaud 下往返 p95 **5.962 ms**（固定開銷 3.0 + 酬載 2.9），**單向 push 0.219 ms、2000 筆零遺失** |
| T5 | Linux 側只有 `i2c-0` 是空的可用匯流排；**通到哪顆腦未定**，要接真裝置才算數 |

結論：**採用 UNO Q**，但橋接要改 1 Mbaud 且控制環改成管線化（雙向單向推送）。
詳見 `../HARDWARE_UNOQ.md` 第 3.1–3.3 節。

跑 T4 前要先做兩件事，否則結果無效：
1. `arduino-router` 的 drop-in 改成 `--serial-baudrate 1000000`，**檔案第一行必須是 `[Service]`**
   （少了它 systemd 會靜靜忽略整個檔案，只有 `journalctl` 裡才看得到
   `Assignment outside of section`）。驗證要用 `systemctl show arduino-router -p ExecStart`，
   `systemctl cat` 印的是檔案內容，看不出有沒有生效。
2. sketch 的 `#define BRIDGE_BAUD` 同步改 `1000000`。兩邊不一致就完全不通。

## 跑完之後

把 `t1_sysinfo.txt`、`t2_bench.txt`／`t2_bench_unoq.json`、`t3_soak.txt`、`t4_bridge.txt`、
`t5_i2c.txt` 收好。這五份輸出足以定案：

- T2/T3 過 → 運算端確定可行，`HARDWARE_UNOQ.md` 第 1 節的估算換成實測值
- T4 過 → 第 6 節的唯一未知數消除，可以照第 5 節開始寫韌體
- T5 → 決定採購清單要不要加 TCA9548A

任何一項不過，`HARDWARE_ESP32.md` 那條路的零件與接線都已完整規劃，直接回退，沒有沉沒成本。
