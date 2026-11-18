# PLEN T11 Policy（尚未上板，2026-09-22 寫好）

App Lab 的 App「PLEN T11 Policy」。首頁 `http://<板子>:7091/` 就是 ON / OFF 頁（空白鍵 = OFF、自動關斷、狀態、策略下拉選單 wide19 / nopot）；
T10 的舊除錯介面搬到 `/legacy`。引擎與 T10 相同（同一份 main.py 加兩個補丁），API 一樣（7091），所以 `deploy/plen_ctl/plen_ctl.py` 不用改。

## 從哪來
複製 2026-09-21 備份的 T10（`logs/stages/2026-09-21_board_apps/t10_walk_app/`）：已含開關補丁、策略選單補丁、膝蓋預設（右膝 CH3 = 135、左膝 CH9 = 50）、
韌體 DEFAULT_DEG 對齊標定檔。只改了兩行：`/` 與 `/ctl` 都送 ON/OFF 頁，舊頁改到 `/legacy`。只帶 wide19（champion/）與 nopot（champion_track3_nopot/）兩包策略。

## 上板
1. 板子回來後先確認沒有 App 在跑（一次只能跑一個）。
2. `./push_to_board.sh` — 複製到 `~/ArduinoApps/t11_policy_app`，已存在就拒絕，最後逐檔比 md5。它**不會啟動** App。
3. 在 App Lab 選「PLEN T11 Policy」按 Run（第一次會編譯＋燒錄）。冷開機後只啟動一次。
4. `plen_ctl.py ovs 0`（每次啟動 ovs 會被洗回 1），再 `plen_ctl.py preflight`。

## 要知道的
- **沒編譯過。** 韌體與 T10 的 sketch 位元組相同，T10 的板上編譯檢查通過過（需要 RPClite 0.3.1 上的 `decoder.h` 補丁，md5 4f4015ef，見 `.claude/worktrees/track1/deploy/unoq_bringup/patches/README.md`）。
- **這是複本，不是共用。** 標定檔與 `plen_imu_mount.json` 各存一份。`plen_imu_mount.json` 帶著目前的軀幹前傾偏移（安裝角 23.27°，原始 8.69°），
  之後在 T10 或 T11 改前傾偏移／膝蓋預設，另一邊不會跟著變。建議只用 T11 調。
- 膝蓋改了 10°：第一次啟動前先吊起來看兩隻膝蓋姿勢。`nopot` 也會吃到同一個前傾偏移，沒有在機器人上跑過。
- 名稱：已有 `t11_rom_app`（PLEN T11 ROM），所以這個資料夾叫 `t11_policy_app`。
