# plen_t3sym_C_combo — 對稱版 C 套（2026-11-11 操作者看影片判定「很讚」）

    checkpoint  logs/rsl_rl/plen_t3_student_ft/2026-11-10_19-01-16_symw_C_combo/model_599.pt
    task        PLEN-Track3-Stand-Wide19-Phys-Sym-StudentFT-v0
    網路        TCN 學生，吃最近 50 幀 × 40 維＝2000 個數字（0.5 秒的記憶）
    輸出        16 個動作，只用 12 個腿關節；手臂 4 個丟掉，固定在預設角度
    站姿        跟 wide19 一樣，兩腳往外撇 ±19 度（不是全零）
    deploy_ref.npz md5 開頭 19089bf74211

## 一句話

模擬裡最好的一套：每回合撐 1689 步（冠軍 799 是 1503），跌倒最少，抖動少 29%。
代價是身體會往旁邊歪 1.4 度（冠軍 799 只歪 0.5 度）。上機時要特別看「會不會歪一邊」。

## 跟以前的上機包哪裡不一樣

1. **有記憶。** 每一步把最新一幀塞到窗口最後面、最舊的擠掉，整個窗口一起丟進網路。
   剛開機那 0.5 秒窗口是全零——訓練時每次重來也是全零，所以這是對的，不用處理。
   板子 app 暖機時會先跑三次推論再「還原」，窗口放在 `history` 裡，會一起被還原成零。
2. **推論比較久。** 電腦上 0.11 ms（wide19 只要 0.02 ms）。板子上估計約 2 ms
   （以前 Track 1 的 TCN 學生量到 1.9 ms，網路大小差不多），預算是 10 ms。
   **上機後第一件事看控制面板的「推論 X ms」**：2–3 ms 正常；超過 6 ms 先停，別放手。
3. **手臂鎖死。** 這套是照論文把手臂鎖住練的，MCU 本來就把手臂停在預設角度，不用改。

## 推上板子（板子 192.168.0.173，API :7091，app `t10_walk_app`）

    cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
    PLEN_T3_BUNDLE=$PWD/deploy/plen_t3sym_C_combo ./deploy/track3_push_to_board.sh push
    PLEN_T3_BUNDLE=$PWD/deploy/plen_t3sym_s0_799  ./deploy/track3_push_to_board.sh push   # 對照組
    ./deploy/track3_push_to_board.sh use plen_t3sym_C_combo    # 切回 C（不用再上傳）
    ./deploy/track3_push_to_board.sh list                       # 板上有哪些包
    ./deploy/track3_push_to_board.sh rollback                   # 回 Track 2 冠軍

每個包在板上都有自己的資料夾 `python/<包名>/`，`champion/` 是目前在用的那一份。
**切換後一定要重啟 app**（`arduino-app-cli app stop/start user:t10_walk_app`），它才會重讀。
控制面板上的策略名稱會顯示 unknown——那是 main.py 的 md5 表沒登記這個包，不影響執行。

## 起飛前檢查（每一條以前都出過事）

1. 冷開機後 **app 只准啟動一次**。所有 CALL 回 `method not available (2)` 時才 stop/start 一次。
2. `/api/state` 的 `raw_len == 68`（韌體真的燒進去）。
3. `/api/prof` 的 `push_enabled` 要是 true；不是就 `/api/mode?m=push`（不然掉到 11 Hz）。
4. **ovs=0**（不掃電位器，抖動少 3.5 倍；這個包本來就不讀電位器）。回 Track 2 冠軍前改回 ovs=1。
5. 左腳 IMU 活著：兩腳數值不同、|a|≈9.8、靜止陀螺 < 0.5。
6. 兩腳看得到往外撇 19 度再放手。

## 怎麼判定好壞（唯一沒騙過人的量法）

- **放手計時**，而且整趟 `outputs`（OE 線）都要是 True——`running` 不算數。
- 扶著時量的傾角是在量你的手，不算。
- 建議順序：C 三趟 → 799 三趟 → C 再三趟（交錯，避免電池越來越沒電造成偏差）。
- 每趟記：放手撐幾秒、往哪邊倒、有沒有歪一邊、有沒有踏步接住。

## 檔案

    policy_fp32.onnx      網路（fp32）
    deploy_ref.npz        合約（二進位），pi5_run.py 讀這個
    deploy_contract.json  同一份合約的文字版，除錯時看這個
    pi5_run.py            板上 runner（範本 scripts/deploy_templates/t3_tcn_pi5_run.py）
    obs/act/frame_sample  512 幀模擬資料，給 `python3 pi5_run.py --parity` 自我檢查
    SOURCE.txt            checkpoint 與 md5

本機已過：`--parity` 最大誤差 5.9e-4（PASS，窗口順序 0 誤差）、`--dry-run` 500 步 0 次超時。
**還沒上過板子。**
