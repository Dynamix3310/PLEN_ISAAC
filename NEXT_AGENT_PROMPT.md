# Track 2 — brief for the next agent

> # ⚠️⚠️⚠️ 2026-09-07 20:20 — GPU 上有兩趟跑到早上。**它不需要你做任何事就會自己跑完**
>
> **先讀完這一段再動手。下面往回的區塊仍然有效，但今天推翻了不少，逐條標在下面。**
>
> ## 0. 現在 GPU 上跑什麼、怎麼判斷跑到哪
>
> ```
> 腳本      /home/dynamix/.claude/jobs/a142f6cb/tmp/night6.sh    20:20 開跑
> 整條 log  .../tmp/night6.log
> 完成標記  grep 'NIGHT5 ALL DONE' .../tmp/night6.log      （沿用 night5 的字串）
>
> Run1  PLEN-Track3-Stand-WideLong-v0     腳掌後緣 +20 mm            訓練 -> ~23:55  量測 -> ~00:55
> Run2  PLEN-Track3-Stand-WideFALong-v0   ＋前後加權推力 (1.4, 0.6)   訓練 -> ~04:25  量測 -> ~05:25
> ```
>
> 兩趟都必須帶 `env.rew_ankle_hip_flat=-40.0`（冠軍配方，cfg 預設仍是 0.0），腳本已經帶了，
> 而且會 grep `params/env.yaml` 確認吃進去。
>
> **判斷「跑完沒」看 log 內容，不要看行程還在不在**（Isaac 印完結果不退出，記憶
> `isaac-hangs-on-clean-exit`）。**`rc=124` 是 timeout 砍的、不是失敗**，結果通常在被砍之前就印完了。
> **沒有掛看門狗，這是刻意的**（2026-09-06 總帳：殺健康的跑 3 個、抓到 0 次卡死）。
>
> ## 1. 事前預測，寫在跑之前，明早拿來驗
>
> ```
> Run1 WideLong    往後推存活 22.3% -> 45~60%    接步比例 5.4% -> 更低（<5%）
> Run2 WideFALong  往後推再升                    接步比例回升
> ```
>
> **若 Run1 的接步比例真的更低，就證明「幾何愈好、愈不踩步」是規律** —— 那對實機是風險
> （真實干擾不照課程來，超過吸收上限又沒有備案就是直接倒），item 2 就從可選變成必要。
>
> ## 2. 冠軍狀態（重要，別搞錯）
>
> ```
> 現任冠軍（暫定）  logs/rsl_rl/plen_teacher/2026-09-07_02-47-57_ah_full/model_2499.pt
>                   md5 4abd0bdb3392ee7ddab38cec5720339c   歸檔 logs/stages/2026-09-07_flatfoot_champion/
> 前冠軍（可退回）  logs/rsl_rl/plen_teacher/2026-09-06_03-07-25_massfix/model_2499.pt
> wide21            logs/rsl_rl/plen_teacher/2026-09-07_14-40-30_wide21/model_2499.pt
>                   **不是冠軍** —— 數字全面更好，但操作者 GUI 判「站姿跨太大步」＋「接步失效」
> ```
>
> 操作者對 wide21 的原話：「現在確實站穩，且不會斗來斗去，但缺點就是看起來跨太大步了」、
> 「接步看起來失效了」、「站姿還是太開，可能要改 ±19 度再訓一趟」。
> **±19 度（腳掌中心距 108 mm）那一趟還沒跑，是欠的。**
>
> ## 3. 今天量到的東西，照重要性排
>
> ### (a) 存活率一定要分方向，不分方向會得到相反結論
>
> ```
> pushed          massfix(窄)   wide21(寬)
>   往左 (+y)        58.6 %       76.1 %
>   往右 (-y)        66.6         72.9
>   往前 (+x)        58.9         63.8
>   往後 (-x)        28.5         22.3     <- 兩台都最爛，3.9 sigma 的差
>   ALL              52.2         55.6
> ```
>
> 「總存活上升 3.4 點」是把「側向 +12」跟「往後 -6.2」平均出來的。
> **`track2_survival_probe.py` 新增 `--by_dir`**（預設關閉，原輸出一字未動）。
> 這是操作者用眼睛先抓到的，不是從數字看出來的。
>
> 幾何完全解釋得了排序（重心在腳掌中心後 9.76 mm）：側向半寬 80.4 mm / 前 41.2 / **後 21.6**，
> 不踩步可吸收速度 0.702 / 0.360 / **0.189** m/s。**站距改不了前後，那是 62.9 mm 的腳掌長度。**
>
> ### (b) 寬站距是把「接步」換成「站著硬吃」，在模擬裡等價
>
> ```
> |dv| 0.20-0.30    有接步%   步幅mm   存活%
>   massfix          94.8      3.9     89.8
>   wide21            5.4      1.6     89.0
> ```
>
> **接步能力還在**（massfix 88-100% 都接），**wide21 不接是因為不需要**。
> **所以不要為接步加獎勵** —— policy 該踩才踩，付錢買它不需要的動作就是買表演。
> 要接步回來就讓它非踩不可（加大前後推力）或修幾何（腳掌加長）。
>
> ### (c) 抖動：三個獎勵項全敗，換預設姿勢一次就成
>
> ```
> rew_step_chatter    形式錯：判別式讀到腳掌邊緣 28 Hz 接觸閃爍，閘門幾乎不開
> rew_foot_flat       形式錯：「傾斜 x 承重比例」被鑽
> rew_ankle_hip_flat  形式對、劑量反應對、獨立量測也對；錯的是因果方向 ——
>                     它把腳掌傾斜 4.28 -> 0.11 mm（真的踩平了），碎步反而 +56%
> ```
>
> wide21（改預設姿勢，髖/踝各 ±21 度）對 massfix：不推時踩步 1.67 -> **0.00** /秒、
> capture point 在支撐區內 18.1% -> **98.5%**、滑移 47.0 -> **1.7 mm/s**、
> 軀幹 35 秒漂移 137 -> **2.9 mm**、訓練回合長度 537 -> **1048**。
>
> ### (d) 摩擦力：加大腳底摩擦力會更糟，止滑墊不要買
>
> ```
>  靜/動摩擦   滑移速度   承重時間在滑  | 踩步/秒  跌倒率
>  0.30/0.25   65.5 mm/s    60.2%      |  0.93    6.7%   <- PETG 大概在這，最好
>  1.20/1.10   35.8         35.0%      |  2.40    9.7%   <- 貼止滑墊大概在這，最差
> ```
>
> 摩擦力只決定腳「用滑的」還是「用踩的」，**腳一定要動**；滑的那端跌最少。
>
> ## 4. 新增的東西（全部 additive，主線 `plen_issac` 一個字沒動）
>
> ```
> PLEN-Track3-Stand-Wide-v0        預設姿勢髖/踝 ±21 度，spawn 0.164 -> 0.1586 m
> PLEN-Track3-Stand-WideFA-v0      ＋ push_axis_scale (1.4, 0.6)
> PLEN-Track3-Stand-WideLong-v0    ＋ 腳掌後緣 +20 mm（新 URDF/USD）
> PLEN-Track3-Stand-WideFALong-v0  兩個都有
> push_axis_scale / sole_extra_back_m        cfg 旗標，預設 (1.0,1.0) / 0.0
> track2_survival_probe.py --by_dir          預設關閉
> scripts/track2_foot_slip_probe.py          腳掌接觸點滑移
> real_urdf/plen_real_m_longsole.urdf  +  usd_real/plen_m_longsole/
> ```
>
> **`sole_extra_back_m` 只告訴獎勵腳掌多大，物理在 USD 裡。兩邊必須同時改，改錯不會報錯。**
>
> ## 5. 今天兩次「先驗證擋下白燒 GPU」，方法要抄走
>
> ```
> 早上  verify 在同一個 process 開兩次 Isaac -> 第二次卡死 900 秒 timeout、無 Traceback，
>       鏈條讀成通過，在沒驗證的 task 上開了 2500 迭代
> 晚上  轉檔後只確認「檔案不一樣」，沒確認盒子往哪邊長 -> 砍掉已跑 10 分鐘的訓練，
>       補兩個獨立驗證（位元組搜尋確認長度、bbox 確認中心）才重開
> ```
>
> **兩次都是把「沒有報錯」當成「通過」。判斷一律要有正面證據。**
> 另外 **Isaac 一個 process 只能開一個環境**，驗證腳本一次只驗一個 task。
>
> ## 6. 拿到結果之後，三件事按順序
>
> 1. **先開 GUI 給操作者看**，而且**要開兩個**：`--push_scale 0`（看站姿與碎步）
>    與預設推力（看接步）。這專案眼睛已經推翻純量八次。
> 2. **存活率一律引用分方向的版本**，並標明判定窗（`--window 300`）。
> 3. **歸檔到 worktree 外**（`logs/stages/`，記憶 `archive-before-worktree-delete`）。
>
> 全部推導在 `logs/stages/2026-09-07_wide_stance/README.md`（290 行）與
> `logs/stages/2026-09-07_friction_and_ankle_hip/README.md`（227 行），都是中文。
>
> ---

> # ⚠️⚠️⚠️ 2026-09-07 —— 冠軍換人了，是操作者的眼睛換的，純量本來說不要換
>
> ```
> 新冠軍（暫定）  logs/rsl_rl/plen_teacher/2026-09-07_02-47-57_ah_full/model_2499.pt
>                 md5 4abd0bdb3392ee7ddab38cec5720339c
> task            PLEN-Track3-Stand-MassFix-v0
> 配方            前冠軍配方 + env.rew_ankle_hip_flat=-40.0   （env.yaml 逐行只差這一行）
> 前冠軍（保留）   logs/rsl_rl/plen_teacher/2026-09-06_03-07-25_massfix/model_2499.pt
> 歸檔            logs/stages/2026-09-07_flatfoot_champion/   （主 repo，含 params 與退回說明）
> ```
>
> 操作者原話（`--push_scale 0` 的 GUI）：
>
> > 腳平有正片貼地，採的平頻感覺差不多。我覺得可以暫時改腳平冠軍，接下來再是看看怎樣修掉碎步
>
> **「暫時」是操作者自己講的。** 本專案硬規則 6（眼睛推翻純量）第七次生效。
>
> **唯一確定的代價：推力存活 ALL 54.7% -> 52.3%（3.7 sigma），而那在無推力的 GUI 裡看不到。**
> 其餘見下面第 2 節那張表。要退回就把 checkpoint 換回 massfix，它原地未動。
>
> ## ⚠️ 兩個會咬人的地方
>
> 1. **`plen_track2_env_cfg.py` 的 `rew_ankle_hip_flat` 預設仍是 0.0**（沒改預設，硬規則 5）。
>    新冠軍是在 `-40.0` 下訓練的，所以**任何 resume 或再訓練都要在命令列重新帶上這個 override**，
>    不帶就等於換了配方，而且不會報錯。
> 2. **磁碟只剩 1.4 GB（99% 滿）。** 開新訓練前先清，一次 2500 迭代的 run 會生一堆 checkpoint。
>
> ## 下一件事：碎步，而獎勵這條路已經走完
>
> 操作者要的是「修掉碎步」。三個獎勵項全部試完全部失敗（見第 2 節），**不要開第四個**。
> 剩下沒被否定的是靜態平衡的物理條件（支撐多邊形大小、重心高度），那是硬體。
>
> ---

> # ⚠️⚠️⚠️ 2026-09-07 08:00 — 隔夜三條鏈全部跑完，GPU 空著。**操作者的兩個問題都有答案了**
>
> **先讀完這一段。下面 2026-09-06 23:37 那個區塊描述的鏈條已經跑完並被取代，它的第 0/4/5/6/7 節仍然有效。**
>
> ## 0. 兩個問題的答案，各一句
>
> ```
> 1. 無推力下不斷抖動   獎勵治不好。三個獎勵項全部試完、全部失敗，權重全留 0.0
> 2. 加大腳底摩擦力      會更糟，不是更好。止滑墊、橡膠腳底都不要買
> ```
>
> **冠軍沒有變，還是 `logs/rsl_rl/plen_teacher/2026-09-06_03-07-25_massfix/model_2499.pt`。**
> 全部資料與推導在主 repo 的 `logs/stages/2026-09-07_friction_and_ankle_hip/README.md`（227 行，中文）。
>
> ## 1. 摩擦力：兩條曲線剛好反向，這是本輪最有價值的一張表
>
> 冠軍、推力 0、五個釘死的摩擦力，加上新寫的 `scripts/track2_foot_slip_probe.py`：
>
> ```
>  靜/動摩擦   滑移速度   承重時間在滑  軀幹淨漂移 | 踩步/秒  跌倒率
>  0.30/0.25   65.5 mm/s    60.2%      148.5 mm  |  0.93    6.7%   <- PETG 大概在這
>  0.45/0.40   55.8         53.5%      136.5     |  1.13    5.9%
>  0.70/0.60   48.1         47.4%      141.5     |  1.80    8.6%
>  0.90/0.80   41.6         41.4%      136.2     |  2.13    8.2%
>  1.20/1.10   35.8         35.0%      137.3     |  2.40    9.7%   <- 貼止滑墊大概在這
>  隨機（訓練條件）47.0        46.7%      137.1     |  1.67      -
> ```
>
> * **溜冰是真的，模擬重現得出來**：0.30 時腳掌承重期間 60% 在滑、65 mm/s。
> * **摩擦力只決定腳「用滑的」還是「用踩的」**：滑移 -45%、踩步 +158%，兩條線反向。
> * **滑的那一端跌最少**（6.7% 對 9.7%，2.4 sigma，五點單調）。
> * **軀幹漂移五個條件都一樣**（136-148 mm，無趨勢）—— 它不是滑到別處去，是原地蹭腳。
>
> 2026-09-04 那次摩擦掃描（0.25 秒判定窗存活率）**作廢**，那指標對什麼都不敏感。
>
> ## 2. 抖動：第三個獎勵項也失敗，但失敗的方式不一樣，這點要記住
>
> `ah_full` = `rew_ankle_hip_flat=-40.0`、2500 迭代，對同 task/seed/迭代數的冠軍，
> `params/env.yaml` 逐行 **只差這一個權重**：
>
> ```
>                           massfix 冠軍   ah_full(-40)   判定
> 腳掌側向傾斜 左/右          -4.28/+3.27   -0.11/+0.68   大幅變平（做到了）
> 不推時踩步/秒                  1.67          2.60       +56% 變差
> capture point 在支撐區內      18.1%         2.07%       大幅變差
> 不推時跌倒率                  7.85%         8.61%       0.8 sigma 持平
> 推力存活 ALL（window 300）    54.7%         52.3%       3.7 sigma 變差
> 推力存活 dv<=0.28             93.1%         93.3%       持平
> ```
>
> **它百分之百做到了宣稱的事，然後證明那件事沒用 —— 「腳掌沒踩平」不是碎步的原因。**
>
> ```
> rew_step_chatter    形式錯：判別式讀到腳掌邊緣 28 Hz 接觸閃爍，閘門幾乎不開
> rew_foot_flat       形式錯：「傾斜 x 承重比例」被鑽，把體重壓到平的那隻腳最省錢
> rew_ankle_hip_flat  形式對、劑量反應對、獨立量測也對；錯的是因果方向
> ```
>
> **三個權重全部留 0.0。不要開第四個獎勵項。**
>
> ## 3. 三個方法論陷阱，各害過這一輪
>
> 1. **`Episode_Reward/*` 全部除以 `max_episode_length_s`**（`plen_track2_env.py:1426`），
>    分母是**上限**不是實際長度，所以**回合短的那一隻手臂會白白讀得比較好**。
>    跨 run 比之前先除以自己的 `Mean episode length`。night2.sh 原本就是直接拿原始值挑劑量。
> 2. **500 迭代的篩選會給相反的符號。** 同一個 `rew_ankle_hip_flat`：500 迭代踩步 4.66 -> 3.40（降），
>    2500 迭代 1.67 -> 2.60（升）。**篩選只能排順序，不能當結論。**
> 3. **沒有空白對照就不要比劑量。** `ankle_hip_err_abs` 是後加的診斷，舊對照跑沒有它；
>    night3.sh 補跑了一隻 500 迭代、權重 0.0 的手臂才能說「-40 真的把它壓下去了」。
>    先例是 `rew_foot_flat` 把自己收費的量推向反方向 —— 只有對照組看得出來。
>
> ## 4. 一個會改寫既有講法的順帶發現
>
> ```
>                         500 迭代對照   冠軍 model_2499 (2500 迭代)
> capture point 在支撐區內   62.6%            18.1%
> 連續站定 >= 0.3 s          20.6%             1.0%
> 去彈跳踩步/秒               4.66             1.67
> ```
>
> **「機器人幾乎沒有靜態平衡」是冠軍練出來的取捨，不是硬體做不到。** 別再用 18% 論證必須改硬體。
> 連帶：**不同訓練長度的 checkpoint 不能互比這些量。**
>
> ## 5. 新增的東西（全部 additive，主線一個字沒動，四道 gate 全過）
>
> ```
> scripts/track2_foot_slip_probe.py   腳掌接觸點滑移。取四角最低者對自己上一步做差分，
>                                     所以繞邊緣滾算 0、被拖著滑才算數；--friction 可釘死
> rew_ankle_hip_flat / ankle_hip_flat_tau_s   已測，留 0.0
> logs/stages/2026-09-07_friction_and_ankle_hip/   本輪全部資料、log、腳本、README
> ```
>
> gate 狀態：bench MATCHES、smoke `--build`/`--hifi` PASSED、**actuator 讀 11 是預期值**、
> capture-point 35/35、`git status` 主線乾淨。
>
> ## 6. 下一步該做什麼
>
> 獎勵這條路對抖動已經走完。剩下沒被否定的解釋只有**靜態平衡的物理條件**（支撐多邊形大小、
> 重心高度），而那是硬體。實機側還欠的三件（延遲削減、UART 尾巴、5 V 軌塌）也沒動過。
>
> **不要為接步排獎勵實驗** —— 2026-09-06 已定案是致動器延遲（落地 160 ms 對預算 125 ms，
> 髖滾轉力矩飽和 0.00），見下面 2026-09-06 區塊第 4 節。
>
> ---

> # ⚠️⚠️⚠️ 2026-09-06 23:37 — GPU 上有一條鏈跑到早上。**它不需要你做任何事就會自己跑完**
>
> **先讀完這一段再動手。下面往回的區塊都還有效，但很多結論已被今天推翻，逐條標在下面。**
>
> ## 0. 操作者要的兩件事（原話）
>
> > 1. 無推力下不斷抖動問題
> > 2. 在實際的可能摩擦力的情況下，減少溜冰接步的狀況，
> >    如果無法解決，測試加大腳底摩擦力是否可以改善
>
> 兩件今晚都排進鏈條了。**第 3 件（接步接不住）已經有答案，不要再排實驗** —— 見第 4 節。
>
> ## 1. GPU 上跑著什麼，怎麼判斷跑到哪
>
> ```
> 腳本      /home/dynamix/.claude/jobs/a142f6cb/tmp/night2.sh    23:37 開跑
> 整條 log  .../tmp/night2.log
> 完成標記  grep 'NIGHT2 ALL DONE' .../tmp/night2.log
> ```
>
> ```bash
> T=/home/dynamix/.claude/jobs/a142f6cb/tmp
> grep -E '^####|^-----|rc=' $T/night2.log | tail -20      # 走到第幾步
> grep -c '^Traceback' $T/train_ah_*.log                   # 應為 0
> ```
>
> **判斷「跑完沒」看 log 內容，不要看行程還在不在** —— Isaac 印完結果不一定退出
> （記憶 `isaac-hangs-on-clean-exit`）。**沒有掛看門狗，這是刻意的**，理由見第 6 節。
>
> 四個部分：
>
> ```
> 1  摩擦力（不訓練）  5 個條件 ＋ 隨機化對照，各量「推力關掉的去彈跳踩步/秒」與「跌倒時間」
> 2  ankle-hip 劑量篩  -10 / -40，各 500 迭代
> 3  兩個劑量的量測    站姿 / 碎步 / 站立時間
> 4  贏的劑量跑滿 2500 ＋ 站姿/碎步/站立/推力存活/接步時序
> ```
>
> **第 4 部分自己挑劑量，挑法是「誰把 `ankle_hip_err_abs` 壓得低」——它自己收費的那個量，
> 不是存活率。** 這是本專案的錨定法（付的錢 ÷ 權重 = 行為），正是它抓到前一個獎勵項
> 把自己的量推向反方向。**腳本裡也寫了：如果兩個劑量都沒把那個量壓下去，就不要跑第 4 部分。**
>
> ## 2. 拿到結果之後，三件事按順序
>
> 1. **先開 GUI 給操作者看。** 這專案的規矩是眼睛推翻純量，已翻過六次。
>    ```bash
>    DISPLAY=:0 python -u scripts/track2_play_stand.py --num_envs 16 \
>      --task PLEN-Track3-Stand-MassFix-v0 --checkpoint $PWD/<ah_full 的 model_*.pt>
>    ```
>    **注意 `play_stand` 把推力釘在訓練上限、每 2–5 秒推一次。** 操作者 2026-09-06 說的
>    「站著很抖、一直在調平衡」就是在這個條件下看到的 —— 那有一部分是**正常的推力恢復**。
>    要判斷「多餘的碎步」請另外開一個 `--push_scale 0` 的對照給他看。
> 2. **不要跟 2026-09-05 以前的任何重心/摩擦數字比。** 都髒了，見第 5 節。
> 3. **歸檔到 worktree 外**（主 repo 的 `logs/stages/`，記憶 `archive-before-worktree-delete`）。
>
> ## 3. 抖動：這是第三個嘗試，前兩個都失敗，原因都量清楚了
>
> ```
> rew_step_chatter    判別式讀到腳掌邊緣 28 Hz 的接觸抖動，不是機器人狀態；只收到 0.5% 的踩地
> rew_foot_flat       有害：權重 4 倍傾斜反而變大、跌倒率 2.1% -> 4.2%，隨劑量單調
>                     成因是「傾斜 × 承重比例」被鑽 —— 把體重壓到比較平的那隻腳最省錢
> rew_ankle_hip_flat  第三個，今晚在跑。罰關節空間的「踝滾轉 − 髖滾轉」
> ```
>
> **兩個失敗的項權重都留在 0.0，不要開。**
>
> 第三個為什麼有理由（`scripts/track2_foot_flat_reach.py`，純運動學、無接觸、無 policy）：
>
> ```
> 在 policy 實際站的 92-99 mm 站距，兩腳可以完全踩平（傾斜 0.000 mm）
> 條件是「每個踝滾轉 = 它自己的髖滾轉」，約 -16 度，離關節極限很遠
>
> policy 實際擺的：右 踝-髖 = -4.47 deg，左 +5.82 deg
> 41 mm 腳掌每傾 1 度抬高一角 0.72 mm  ->  4.5-5.8 度正好就是量到的傾斜
> ```
>
> **踩平做得到 -> 傾斜是 policy 的選擇 -> 獎勵有機會修。** 前一個失敗是**形式錯不是方向錯**。
>
> **還沒被否定的大解釋**：capture point 只有 18%（低通後）的時間在支撐多邊形內，
> **機器人幾乎沒有靜態平衡，是靠不斷踩步在站。若如此，碎步不是缺陷而是策略**，
> 那就要從「讓靜態平衡變可能」下手（支撐多邊形、重心高度），而那是硬體。
>
> ## 4. 接步：已有答案，**不要再為它排獎勵實驗**
>
> ```
> 致死推力事件 678，其中 602（89%）是「踩了才死」
> 存活者 375/376（99.7%）把 capture point 收回支撐區內
> 步幅隨推力放大 1.6 -> 23.1 mm      <- 決策是對的
> 落地時間卡在 160 ms，預算 125 ms   <- 來不及
> 髖滾轉力矩飽和 0.00（門檻 0.50）   <- 力矩根本沒到頂
> ```
>
> **這推翻 2026-09-05「MG90S 橫向力矩天花板害它不接步」的歸因**（那個 94.6% 的算式本身沒錯，
> 純幾何＋規格書，但實際跑起來力矩沒飽和）。真正的限制是**致動器延遲**：
> 模擬自己的舵機 gain 0.501 / lag 100 ms ＋ transport 17-28 ms ≈ 160 ms。
> **獎勵改不動 100 ms 的延遲。** 能動的是硬體（更快舵機）或控制迴路
> （TRACK2_HANDOFF 的 item 3/4：200 Hz tick、感測器路徑）。
> 推力 1.0 / 0.5 / 0.25 存活 65.9% / 93.4% / 96.3%，能力邊界約 **dv 0.28 m/s**。
>
> ## 5. 2026-09-06 推翻掉的東西（別再照舊的講）
>
> ```
> 「800 g 太重所以站不住 / MG90S 撐不住 / 43% 一秒內倒」
>     全部是 com_displacement 累加 bug 造成的假象。同一顆 checkpoint 換正確量測：
>     跌倒 43.1% -> 5.0%、中位 0.33 s -> 14.84 s。見記憶 com-randomisation-accumulates
> 「模擬的重心還是太後」
>     乾淨掃描下只偏後約 4 mm，在可站窗口內。改 URDF 不急
> 2026-09-04/05 的兩張重心掃描表、2026-09-04 的摩擦掃描
>     全部作廢（前者被累加 bug 污染，後者指標對什麼都不敏感）
> 「加寬重心隨機化帶子會比較好」
>     假說已測已否定（8.1% 對 8.7%，0.6 個標準誤）
> ```
>
> ## 6. 兩個工具陷阱，各害死過跑
>
> * **看門狗停用，不要再開。** `hangkill*.sh` 用「同類 log 裡最新的那個」判卡死，
>   glob 每加一階段就漏一次，於是把健康的行程當卡死砍掉。
>   **2026-09-06 總帳：殺掉 3 個健康的跑，抓到 0 次真正卡死。** 不報錯：rc=0、無 Traceback、
>   26 秒就「跑完」500 迭代。每步各自的 `timeout` 才是保護。
> * **殺鏈條要用 PID 不要用 pattern。** pattern 會連自己的 shell 一起殺（硬規則 8），
>   而且**殺父不殺子** —— 2026-09-06 因此一度兩個 Isaac 同時吃同一張卡，完全不報錯，
>   症狀只有 `ps -eo pid,args | grep '[p]ython -u scripts'` 冒出兩行。
>
> ## 7. 今天新增的工具與旋鈕（全部 additive，主線一個字沒動）
>
> ```
> PLEN-Track3-Stand-MassFix-v0      質心 bug 修好的 task（今天的冠軍 model_2499 出自這裡）
> PLEN-Track3-Stand-MassWide-v0     帶子寬 3 倍，用來讓重心掃描全部落在分布內
> rew_ankle_hip_flat / ankle_hip_flat_tau_s      預設 0.0
> rew_foot_flat / rew_step_chatter               預設 0.0，**已證實無效或有害，別開**
> scripts/track2_com_drift_probe.py    質心累加 bug 的量測工具
> scripts/track2_chatter_probe.py      推力關掉時的去彈跳踩步/秒、站定比例；有 --friction
> scripts/track2_foot_flat_reach.py    運動學可達性；--checkpoint 可量 policy 偏多少
> ```
>
> 四道 gate 全在預期狀態（smoke `--build`/`--hifi` PASSED、bench MATCHES、
> **actuator 讀 11 就是預期值不是回歸**、capture-point 35/35）。
>
> ---


> # ⚠️⚠️ 2026-09-05 16:36 — 模擬的機器人只有實機一半重。這推翻了很多東西，先讀完
>
> **操作者把機器人放上秤：含配重約 800 g。模擬用的 URDF 是 356 g。**
> **模擬只有實機的 44%。** 不是誤差，是模型漏掉了一半的質量。
>
> 缺在哪（`BOM.md` 有完整帳與零件表，那也是本專案第一份 BOM）：
>
> ```
> 電子＋線材＋五金    236.0 g   29.5%   模型完全沒有這個類別
> 沒建模的 8 顆舵機   120.0 g   15.0%   全部在腿上
> 配重（訓練後才加）   74.0 g    9.2%
> 既有 10 顆低估       14.0 g    1.8%   13.6 -> 15 g
> ────────────────────────────
> 合計缺口            444.0 g   55.5%
> ```
>
> **最要命的一項：擺腿慣量。**
>
> ```
> 模型一條腿                              39.4 g
> 實機一條腿（6 顆舵機 ×15 g ＋ 結構 25.8）  115.8 g
> 比值                                    2.94 倍
> => 同樣力矩，實機的腿只有模擬 34% 的加速度
> ```
>
> 這直接對上 2026-09-04 操作者的觀察：「模擬中跨步時機器人會有一段時間是懸空的，但實體機器人
> 沒看到這事發生」。**模擬裡輕飄飄的腿抬得起來，實機重 2.94 倍的腿抬不起來。**
> 這是目前唯一有量化支撐的結構性解釋，而且不是調獎勵能修的。
>
> ## ⏳ GPU 上有一趟訓練正在跑，那是你接手的第一件事
>
> **2026-09-05 16:36 開跑，約 20:15 訓練完成，之後自動接三項量測，全部跑完約 21:30。**
> 上一個 session 在 16:40 左右交班，訓練與量測**都不需要你做任何事就會自己跑完**。
>
> ```
> task      PLEN-Track3-Stand-Mass-v0
> run       logs/rsl_rl/plen_teacher/2026-09-05_16-36-14_mass
> 設定      4096 envs、2500 迭代、seed 0
> 訓練 log  /home/dynamix/.claude/jobs/d86073fa/tmp/train_mass.log
> 鏈條 log  /home/dynamix/.claude/jobs/d86073fa/tmp/mass_chain.log
> 鏈條腳本  /home/dynamix/.claude/jobs/d86073fa/tmp/train_mass_chain.sh
> 卡死清除  /home/dynamix/.claude/jobs/d86073fa/tmp/hangkill_mass.sh（已 setsid 脫鉤在跑）
> ```
>
> ### 怎麼判斷跑到哪了
>
> ```bash
> grep -E 'ETA|Iteration time' .../tmp/train_mass.log | tail -2     # 訓練進度
> grep -c '^Traceback' .../tmp/train_mass.log                       # 應為 0
> tail -40 .../tmp/mass_chain.log                                   # 鏈條走到第幾步
> grep 'MASS CHAIN DONE' .../tmp/mass_chain.log                     # 有這行就是全部跑完
> ```
>
> **判斷「跑完沒」看 log 內容，不要看行程還在不在** —— Isaac 印完結果不一定退出（記憶
> `isaac-hangs-on-clean-exit`）。鏈條每步各自包 `timeout`，另外掛了 `hangkill_mass.sh`：
> 看到 log 裡的完成標記、且該 log 已 120 秒沒動靜、而行程還活著，就砍掉讓鏈條前進。
> 它只判每種 log 裡最新的那個，所以不會誤殺正在跑的步驟。
>
> ### 三項量測，以及哪一項最重要
>
> ```
> 1  track2_flight_phase.py   離地高度   -> .../tmp/mass_flight.log
> 2  track2_standtime.py      站立時間   -> .../tmp/mass_stand.log
> 3  track2_survival_probe.py 推力存活   -> .../tmp/mass_surv.log   (window 300)
> ```
>
> **離地高度排第一。** 舊的 356 g 機器人擺動腳中位只離地 **1.2 mm**、滯空 55 ms
> （2026-09-04 量的，1920 機器人秒、3801 次離地）。腿重了 2.94 倍之後：
>
> * **離地仍然有** -> 模擬與實機的差距換了位置，要重新找，質量不是唯一答案；
> * **離地掉到接近 0** -> **複製出了實機的症狀，這是好消息** —— 模擬終於能重現「腳抬不起來」，
>   之後的改動就有可量測的靶。
>
> ### 拿到結果之後，三件事按順序
>
> 1. **先開 GUI 給操作者看。** 這專案的規矩是眼睛推翻純量，已經翻過六次。
>    `bash /home/dynamix/.claude/jobs/d86073fa/tmp/gui.sh` 有現成的（要加一個 `mass` 分支，
>    或直接用 `scripts/track2_play_stand.py --task PLEN-Track3-Stand-Mass-v0`）。
> 2. **不要跟任何舊數字比。** 800 g、腿 2.94 倍重，等於換了一台機器。
>    `80.1% / 62.5% / 30720 機器人秒零跌倒` 那些基準**全部屬於 356 g 那台**。
>    這趟量到的就是新機器人的第一組基準，之後才有東西可比。
> 3. **把資料歸檔到 worktree 外**（`logs/stages/`，見記憶 `archive-before-worktree-delete`）。
>
> ### 如果訓練失敗了
>
> log 裡有 `Traceback` 就先讀那個。若鏈條整個死掉而 checkpoint 有存到，
> `train_mass_chain.sh` 後半段的三個量測可以照抄出來單獨跑（它會自己找最新的 `*_mass` 目錄，
> 沒有 `model_2499.pt` 就退而用最後一個 checkpoint，並在 log 裡標明）。
>
> ## 全部是新增的，舊東西一個都沒動
>
> ```
> real_urdf/plen_real_m.urdf          新 URDF（原檔沒動，另存 .orig_backup）
> usd_real/plen_m/                    新 USD（幾何檔與原版位元組數相同，只有物理檔不同）
> PLEN-Track3-Stand-Mass-v0           新 task
> assets_track2.py  +PLEN_M_CFG / PLEN_M_CFG_HIFI
> plen_track2_env_cfg.py  +PlenTrack3StandMassEnvCfg
> ```
>
> **冠軍、as5x、對照組全部照舊可跑、意義不變。** 四道 gate 全過（bench table、smoke、
> actuator 11 項、capture-point 35/35），主線 `tasks/direct/plen_issac` 一個字沒動。
>
> ## 三個順帶修掉的舊錯誤，別再照舊的講
>
> **1. `com_range` 從來不是全身毫米。** 那個事件只移動 `torso` 一個剛體（舊模型佔 17.5%），
> 所以 2026-09-04 那張「重心後移 2cm」的表，**實際只移了全身重心 4 mm**。數字沒錯，標籤錯了 ——
> 真正的意思是「全身重心往後 4 mm，存活就掉 18 個百分點」，敏感度是原本以為的五倍。
> 新 task 改成打 `torso` + `battery`（43.1%），實測增益 0.431 mm/mm、零軸間串擾。
> **不要改成打全部剛體** —— 實測會把 39% 的橫向偏移串進純前後的請求（腳掌等連桿座標系是轉過的）。
>
> **2. `TRACK2_SIM2REAL.md:467` 說「雙肘實機沒有舵機」是錯的。** 操作者確認 **18 軸全部裝了
> 舵機**，只有雙肘沒接線。未接線的舵機照樣有重量。`TRACK2_PLAN.md:295` 那句才是對的。
>
> **3. `add_base_mass` 已改對稱。** 舊的是 U(0, +100 g)，在 356 g 上代表「不知道多重」，合理；
> 現在質量量出來了，單邊分佈等於系統性多加 50 g。新 task 用 U(−50, +50) g。
>
> ## 質量修好之後的重心（模擬側，已算）
>
> ```
>              總重     重心 x    後方餘裕   離地
> 舊模型       356 g    -7.88 mm   25.3 mm   142.9 mm
> 新模型       800 g    -9.76 mm   23.4 mm   132.3 mm
> ```
>
> 補質量**沒有讓它變穩**（重心只降 4.7 mm，因為 236 g 電子在軀幹高度，抵消了腿部變重的效果）。
> 帶來的是慣量與後移，兩件都是壞消息，而且都是模擬先前看不到的。
>
> 後方電子堆疊的位置沒有精確量測（操作者量到「往後延伸約 25 mm」），所以改用隨機化涵蓋：
> `com_range` 前後 ±8 mm 全身，範圍蓋住 −1.5 到 −17.5 mm，把所有合理擺法都包進去。
>
> ## 還沒做、值得做的量測（都不用 GPU）
>
> ```
> [ ] 單顆 MG90S 秤重          驗證 15 g（目前是假設，被抄了無數次）
> [ ] UNO Q 板單獨秤           236 g 電子裡最大的未知數，逐項估算比減法少了 71 g
> [ ] 洞洞板總成單獨秤          同上
> ```
>
> ---
>
> ## 上一件事已結案：`rew_joint_velocities` 劑量反應（2026-09-05 08:51）
>
> **結論：純速度懲罰不是正確的旋鈕。** 完整資料在
> `logs/stages/2026-09-05_jv_dose_response/README.md`。
>
> ```
>                       control    jv20x    jv50x     as5x
> 權重                  -0.0005    -0.01   -0.025   （改的是 action_smoothness）
> 原始關節速度            16.5     13.9     10.1     15.1
> 落腳次數/秒             2.05     2.24     2.19     2.09
> 推力存活 ALL            80.1     81.3     62.9     85.0
> 重心後移 dv<=0.28       90.1     81.9     78.6     96.4
> ```
>
> * **關節確實變慢，但碎步變多**（2.05 → 2.24）。純速度懲罰連正常跨步一起罰，policy 最省錢的
>   解法就是每步做小做多 —— 正好是操作者不要的方向。
> * **50 倍把接步刪掉了**：不推時 99.9% 完全正常，一被推就崩（dv 0.56 是 52.4 → 21.0）。
>   與當年 `rew_base_rotation=-60` 同型態，差別是這次有對照組與劑量。
> * **`rew_action_smoothness` 5 倍（as5x）勝出**：振盪量砍半、推力存活 +4.9、重心後移那格
>   90.1 → 96.4（n≈2300，約 8 個標準誤）。**但落腳頻率沒降**，所以它買到的是韌性不是外觀。
> * **操作者的 GUI 判決**：「感覺慢一點，但好像差不多，接步還在」—— 保留，未升為冠軍。
>
> **注意 as5x 是在 356 g 的舊機器人上訓練的**，質量修正後所有基準都要重建。
>
> 方法上要帶走的兩條：**「原始關節速度 = 付的錢 ÷ 權重」才是行為錨點**（只看 logged penalty
> 會把「權重變大」誤讀成「行為改變」，null 行為給的就是剛好 20 倍）；**落腳次數必須除以回合秒數**
> （回合變長會免費多收落腳）。不推的站立時間四組全零跌倒，天花板效應，別再拿它當鑑別指標。


> ## ⚠️ 2026-09-05 凌晨。已被上面那段取代一半，仍有效的部分見內文
>
> **目前最大的 sim2real gap 是重心後移（電池包）**，而且實機側已有定性印證。
>
> 第一次把兩邊放在同一種量測上：模擬預設條件、完全不推、30720 機器人秒 **零跌倒**；
> 實機同條件中位 **2.77 秒**。（不是「99% vs 2.77 秒」，那個對比已作廢。）
>
> 重心掃描，判定窗 3 秒，**前向是對照組**：
>
> ```
>                               ALL              dv<=0.28（幾乎沒推）
> 基準  重心隨機化 ±1cm        80.1%             100.0%
> 重心前移 2cm ← 對照           83.0%              98.3%
> 重心後移 2cm（電池包）        62.5%              90.1%
> 重心後移 3cm                  45.2%              64.9%
> ```
>
> 前移與後移同樣偏離訓練範圍 ±1cm 一倍，**前移幾乎沒代價、後移明顯掉** —— 所以不是
> 「離開訓練分布就崩」，是方向專屬。`dv<=0.28` 這欄之前在所有條件下都 100.0%
> （含摩擦 0.30/0.25），**後移 3cm 是第一個打破它的**，也是唯一能在模擬重現實機
> 「沒人碰也自己倒」的條件。
>
> ### 你的第一件事：量實機加配重的站立秒數
>
> 操作者 2026-09-04 深夜已在機器人前面加配重，回報「站得久很多」，**但沒量**。
> **拿到秒數之前不要開重訓，也不要用它算 gap 大小。** 量法：`deploy/track3_handsoff_timer.py`，
> 全程確認 `outputs` True，至少三趟比中位數，對照無配重基準中位 2.77 秒，
> 並記下配重重量與相對腳踝的水平距離。
>
> 之後二選一：加配重／移電池（治標，快）；或把 `com_displacement` 的 `com_range`
> （現為每軸 ±0.01 m）拉大後重訓（治本，4096 envs）。Track 2 走路多半躲不掉治本。
>
> ### 順帶
>
> 判定窗 0.25 秒 vs 3 秒 = ALL 99.2% vs 80.1%，引用存活率一律標判定窗。
> 摩擦掃描要重做、觀測分布要用可比取樣重做、左膝 `adc2deg` 方向反了要修。
> 細節見 `TRACK2_LOG.md` 最後一節與 `TRACK2_SIM2REAL.md` 第 8 節。


> ## ⚠️⚠️ 2026-09-04 晚間。這一段又推翻了下面那個 09-04 區塊的一半，先讀完再動手
>
> 那天早上寫的東西有兩條是錯的，都是當天下午自己量掉的。**下面那個 READ THIS FIRST 區塊
> 仍然有效的部分是硬體與流程，被推翻的是「差距在哪」的判斷。**
>
> ### 錯誤一，也是今天最重要的一條：99% 存活不是存活
>
> ```python
> push_recovery_window_steps = 25      # 25 步 @ 100 Hz = 0.25 秒
> ```
>
> `track2_survival_probe.py` 報的是「**每次被推之後的 0.25 秒內有沒有倒**」，不是回合存活率。
> 被推、撐過 250 毫秒、第 2 秒才倒 —— 那次推力記為「存活」。`n=16324` 是推力事件數。
>
> **所以「模擬 99% vs 實機 2.77 秒」這個對比從頭到尾無效**，那是本專案史上第 N 次
> 「兩個數字不是同一個量測」。**同一天的摩擦掃描結論也一併作廢** —— 三組 100% 只證明
> 這個指標對摩擦不敏感。
>
> 這是操作者看 GUI 抓到的（「我看 GUI 他常常跌倒啊」），不是從數字看出來的。
>
> **正確工具已建好**：`scripts/track2_standtime.py`（關掉推力，量倒下時間分布）、
> `track2_survival_probe.py --window 300`（把判定窗拉到 3 秒）。
>
> ### 錯誤二：「擺動腳不離地」是錯的前提
>
> 模擬裡量了 1920 機器人秒、3801 次離地：**中位離地 1.2 mm、滯空 55 ms，超過 1 cm 只佔 6.9%**。
> **模擬的 Stand 策略也沒在跨大步。** 操作者看到實機「雙腳都在地上」跟模擬一致，不是落差。
> `TRACK2_SIM2REAL.md` 的第 1c 節已標為 RETRACTED。工具 `scripts/track2_flight_phase.py`。
>
> ### 連帶排除掉的（都有量測，不要重做）
>
> ```
> 致動器追蹤   同一套分析兩邊量：模擬承重 gain 0.501 / lag 100ms
>              對 實機承重 0.684 / 110ms、實機空載 0.744 與 0.795 / 100ms
>              模擬給的馬達比實機更差卻站得住 -> 不要為致動器安排重訓
> IMU 安裝角    實機 torso_grav 讀得到 [0,0,-1]，修正有效，沒有永久傾斜
> 預設姿勢/sign 操作者先前已驗過 URDF 與舵機預設一致；sign 只有 CH0/CH6 是 -1
> ```
>
> ### 硬體：左膝舵機的地線斷過，那一條線解釋了當天一整批怪象
>
> 那條線同時是舵機驅動回流**和**電位器參考。斷掉時：十條 ADC 全滅、追蹤實驗兩趟零重現、
> 放手站立從 5.75 秒中位掉到 1.19 秒、預擺傾角在 7–22 度亂跳。修好後預擺釘在 13.4 度不動，
> 下一趟就跑出 **10.02 秒，專案新高**。**修的時候要加應力消除** —— 同一條線一天內斷兩次。
>
> ### 板子的三個新陷阱
>
> * **冷開機後 push 模式可能沒開**，幀率掉到 11 Hz 而 `/api/state` 的 `frames`/`push_hz`
>   會凍結在舊值看起來很正常。查 `/api/prof` 的 `push_enabled`，用 `POST /api/mode?m=push` 修
> * **`max_cmd_gap_ms` 是累計最大值**，趟與趟之間不歸零。每趟開跑前先記基線，
>   否則會把舊值當成這趟的故障。`cmd_gaps_over_wd` 才是「真的超過看門狗幾次」
> * **`watchdog_trips` 出現 1 通常是啟動窗口的正常現象**，不是故障 ——
>   同一趟的 `cmd_gaps_over_wd` 是 0 就代表執行中沒有任何一次超過看門狗
>
> ### Isaac 也有一個
>
> **跑完印出結果之後會卡在關閉不退出**，序列腳本會整串卡死在一個已經做完事的行程上，
> 當天為此白等半小時。判斷看 log 的 mtime，砍法 `pkill -f '^python -u scripts/<name>\.py'`。
> 寫序列腳本要**每個條件各自包 timeout**，只在最外層包一個大的沒有用。
>
> ### 剩下的嫌疑，以及為什麼是這個順序
>
> 1. **重心偏移（電池包）** —— 操作者的實體觀察：實機常因背部重量後傾。模擬的重心隨機化
>    只有 ±1 公分，超過就是分布違反。`--com X Y Z` 可釘住。**前向必須當對照組**：
>    前後一樣糟就不是「電池在背後」，而是「重心只要偏就不行」，解法完全不同
> 2. **摩擦力用正確指標重測**
> 3. **觀測分布比對** —— 2026-09-04 抓過但不可用（實機樣本大半在倒、模擬幾乎都站著，
>    直接比會把行為差異誤讀成感測器差異）。已知腳掌加速度計在 ±2g 飽和
> 4. **質量對 URDF** —— 需要秤，有落差就是重訓等級
>
> 還沒解釋的線索：實機九筆有效成績 **0.40 到 10.02 秒，散了 25 倍**，
> 而且起始擺得越正的反而倒得越快。模擬沒有這種變異。
>
> 當天的工具都已 commit（`eb278cf`），資料在
> `logs/stages/2026-09-04_track3_cmd_tracking/`（README 123 行，含被取代的舊版）。
>
> ---
>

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
