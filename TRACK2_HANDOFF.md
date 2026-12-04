# Track 2 handoff — current state, 2026-09-06/07

> # ⚠️⚠️ 2026-09-06 23:37 — GPU 上有一條鏈在跑到早上。這是你接手的第一件事
>
> **先讀這一段。下面的區塊按時間往回，都還有效。**
>
> ## 一、GPU 上跑著什麼
>
> ```
> 腳本   /home/dynamix/.claude/jobs/a142f6cb/tmp/night2.sh     23:37 開跑
> log    .../tmp/night2.log            <- 整條鏈
> 完成標記  grep 'NIGHT2 ALL DONE' .../tmp/night2.log
> 沒有看門狗（理由見第五節），每一步各自包 timeout
> ```
>
> 四個部分，依序：
>
> ```
> 1  摩擦力（不訓練）    5 個摩擦條件 × (碎步探針 ＋ 站立時間) ＋ 隨機化對照   約 45 分
> 2  ankle-hip 劑量篩選  -10 / -40，各 500 迭代                              約 90 分
> 3  兩個劑量的量測      站姿 / 碎步 / 站立時間                              約 30 分
> 4  贏的劑量跑滿 2500   ＋ 站姿/碎步/站立/推力存活/接步時序                 約 4 小時
> ```
>
> **第 4 部分會自己挑劑量**，挑法是「哪一個把 `ankle_hip_err_abs` 壓得比較低」——
> 也就是**它自己收費的那個量**，不是存活率。這是本專案的錨定法
> （「付的錢 ÷ 權重 = 行為」），而且正是這個錨定法抓到 `rew_foot_flat` 把自己的量推向反方向。
>
> ## 二、操作者要的兩件事，以及現在做到哪
>
> > 1. 無推力下不斷抖動  2. 在實際的可能摩擦力下減少溜冰接步，
> > 如果無法解決，測試加大腳底摩擦力是否可以改善
>
> ### 抖動：這是第三個嘗試，前兩個都失敗且原因都量清楚了
>
> ```
> rew_step_chatter   判別式讀到腳掌邊緣 28 Hz 的接觸抖動，不是機器人狀態，只收到 0.5% 的踩地
> rew_foot_flat      有害：權重 4 倍，傾斜反而變大，跌倒率 2.1% -> 4.2%，隨劑量單調
>                    成因是「傾斜 × 承重比例」被鑽 —— 把體重壓到比較平的那隻腳最省錢
> rew_ankle_hip_flat 第三個。罰關節空間的「踝滾轉 − 髖滾轉」  <- 今晚在跑
> ```
>
> **第三個為什麼有理由成立**（`scripts/track2_foot_flat_reach.py`，純運動學、無接觸、無 policy）：
>
> ```
> 在 policy 實際站的 92-99 mm 站距，兩腳可以完全踩平（傾斜 0.000 mm）
> 條件是「每個踝滾轉 = 它自己的髖滾轉」，約 -16 度，離關節極限很遠
>
> 而 policy 實際擺的是：
>   右  髖 -13.51  踝 -17.98   踝-髖 = -4.47 deg
>   左  髖 +14.60  踝 +20.42   踝-髖 = +5.82 deg
> ```
>
> 41 mm 的腳掌每傾 1 度抬高一角 0.72 mm，所以 4.5–5.8 度**正好就是量到的傾斜**。
> **踩平做得到、離極限很遠，所以那是 policy 的選擇，不是運動學限制** ——
> 和操作者說的「反正實體是可以」一致。前一個失敗是**形式錯不是方向錯**。
>
> ### 摩擦力：第 1 部分在量，而且舊結論已作廢
>
> 2026-09-04 那次摩擦掃描**作廢**（它的指標是 0.25 秒推力存活，對什麼都不敏感）。
> 這次用兩個會動的指標：**推力關掉時的去彈跳踩步/秒**、**跌倒時間**。
> 條件：`0.30/0.25`（PETG 實際下限）、`0.45/0.40`（PETG 上限）、`0.70/0.60`、
> `0.90/0.80`、`1.20/1.10`（貼止滑材料），外加**隨機化對照**（訓練時的 0.4-1.0 / 0.3-0.9）。
> **PETG 的真實值在訓練範圍的下緣或以下**，所以那兩格是外插，讀的時候要標明。
>
> ## 三、接步：已經有答案了，**不要再為它排獎勵實驗**
>
> ```
> 致死推力事件 678，其中 602（89%）是「踩了才死」
> 存活者 375/376（99.7%）把 capture point 收回支撐區內
> 步幅隨推力放大 1.6 -> 23.1 mm     <- 決策是對的
> 落地時間卡在 160 ms，預算 125 ms  <- 來不及
> 髖滾轉力矩飽和 0.00（門檻 0.50）  <- 力矩根本沒到頂
> ```
>
> **這推翻 2026-09-05「MG90S 橫向力矩天花板」的歸因。** 限制是致動器延遲
> （模擬的舵機 gain 0.501 / lag 100 ms ＋ transport 17-28 ms ≈ 160 ms）。
> **獎勵改不動 100 ms 的延遲。** 能動的是硬體或控制迴路（item 3/4）。
> 推力 1.0 / 0.5 / 0.25 的存活是 65.9% / 93.4% / 96.3%，能力邊界約 dv 0.28 m/s。
>
> ## 四、今晚新增的東西（全部 additive，主線一個字沒動）
>
> ```
> rew_ankle_hip_flat + ankle_hip_flat_tau_s   plen_track2_env_cfg.py，預設 0.0
> scripts/track2_foot_flat_reach.py           運動學可達性 ＋ --checkpoint 量 policy 偏多少
> scripts/track2_chatter_probe.py             推力關掉時的去彈跳踩步/秒、站定比例；有 --friction
> track2_stance_diag.py                       修 --task 沒吃進 cfg；體重/重心高度改成從模擬讀
> ```
>
> 四道 gate：smoke `--build` 與 `--hifi` 都 PASSED、bench MATCHES、
> actuator 讀 11（＝預期值）、capture-point 35/35。
>
> ## 五、看門狗停用，不要再開
>
> `hangkill*.sh` 用「同類 log 裡最新的那個」判斷卡死，而 glob 每加一個新階段就會漏一次，
> 於是把正在跑的健康行程當成卡死砍掉。**2026-09-06 的總帳：殺掉 3 個健康的跑
> （cross_a、cross_b、flat_20），抓到 0 次真正卡死。** 症狀不報錯：rc=0、無 Traceback、
> 但 26 秒就「跑完」500 迭代。每步各自的 `timeout` 才是保護。
>
> 另外殺鏈條**要用 PID 不要用 pattern**：pattern 會連自己的 shell 一起殺（硬規則 8），
> 而且**殺父不殺子** —— 2026-09-06 因此一度有兩個 Isaac 同時吃同一張卡。
>
> ---


> # ⚠️ 2026-09-06 下午 — 操作者看過 GUI。接步是延遲牆；碎步兩個獎勵想法都失敗
>
> 完整資料 `logs/stages/2026-09-06_skating_and_catch_step/`（README 246 行）。
>
> ## 操作者的 GUI 判決
>
> > 確實大部分都沒有自己倒，但**站著的時候很抖，感覺是一直在不斷調平衡**。
> > **會接但大部分都失敗**，可能可以調小推力試看看。嘗試修溜冰碎步。
>
> ## 一、接步：落地晚 45 ms。**不要再為它排獎勵實驗**
>
> ```
> 致死推力事件 678，其中 602（89%）是「踩了才死」
> 存活者 375/376（99.7%）把 capture point 收回支撐區內
> 步幅隨推力放大 1.6 -> 23.1 mm      <- 決策是對的
> 落地時間卡在 160 ms，預算 125 ms   <- 來不及
> 髖滾轉力矩飽和 0.00（門檻 0.50）   <- 力矩完全沒到頂
> ```
>
> **這推翻 2026-09-05「MG90S 橫向力矩天花板害它不接步」的歸因。** 94.6% 那個算式本身沒錯
> （純幾何＋規格書），但實際跑起來力矩根本沒飽和。真正的限制是致動器延遲
> （模擬自己的舵機 gain 0.501 / lag 100 ms ＋ transport 17–28 ms ≈ 160）。
> **獎勵函數改不動 100 ms 的延遲。** 能動的只有硬體或控制迴路（item 3/4）。
>
> 操作者的「調小推力」猜對了：push_scale 1.0/0.5/0.25 存活 **65.9% / 93.4% / 96.3%**，
> 能力邊界約 **dv 0.28 m/s**。
>
> ## 二、碎步：兩個獎勵項，兩次失敗，各有可量測的原因
>
> **`rew_step_chatter`**（只在「站得住卻還踩地」時收費，接步免費）—— 三個劑量完全沒動行為，
> 只收到 0.5% 的踩地。原因：**capture point 在支撐區內 70.9% 的時間，卻從來沒有連續 0.3 秒
> 在裡面** —— 腳掌邊緣每秒跳 28 次，支撐多邊形跟著跳，計時器一直歸零。gate 讀到的是接觸抖動。
> 低通之後（tau 0.15 s）：在區內 18.12%、連續 0.3 s 的只有 1.00%。
>
> **`rew_foot_flat`**（罰腳底傾斜、按承重比例加權）—— **有害，不是無效**：
>
> ```
>                         對照(0)   -20      -80
> foot_tilt_abs             n/a    0.0020   0.0023   <- 權重 4 倍，量反而變大
> 腳掌著地角數 (8=全平)      4.0      4.0      3.0
> 左/右側傾 med mm       -0.91/+0.73 -1.33/+0.84 -2.44/+2.03
> 模型謊報「你很穩」        15.4%    17.1%    19.0%
> 跌倒佔回合                2.1%     2.6%     4.2%
> ```
>
> 「付的錢 ÷ 權重」＝ 0.00202 對 0.00227。**方向相反，不是劑量不夠。**
> 成因：收費是 `傾斜 × 承重比例`，總和恆為 1，最省錢的解法是**把體重壓到比較平的那隻腳**。
> **兩個項的權重都留在 0.0，不要開。**
>
> ## 三、還沒被否定的解釋，以及下一步（不用 GPU）
>
> capture point 只有 18%（低通後）的時間在支撐多邊形內 —— **機器人幾乎沒有靜態平衡，
> 它是靠不斷踩步在站。如果這是真的，碎步不是缺陷而是策略。**
>
> **下一個該做的量測：在量到的 92–96 mm 站距下，踝滾轉行程能不能讓兩腳同時貼平？**
> 髖滾轉是**平行不是鏡像**（見下文 open questions），對稱姿勢需要反對稱指令。
> 若運動學上做不到，**任何獎勵都修不了腳掌傾斜**，這半天兩次失敗就有統一解釋。
>
> ## 四、順手修掉的，以及一個自己造成的混淆
>
> * `track2_stance_diag.py` 的 `--task` 沒被吃進 cfg（硬寫 `PlenTrack2StandEnvCfg`）——
>   **本專案清單上的第 3 條錯誤**；同一支腳本的體重與重心高度硬編碼成 356 g 那台的值，已改成
>   從模擬讀（也順便驗證模擬質量是對的：雙腳 Fz 中位 7.55 N ≈ 800 g × 9.81）。
> * **看門狗停用**：`hangkill*.sh` 的 glob 每加一階段就漏一次，本輪**殺掉 3 個健康的跑、
>   抓到 0 次真正卡死**。每步各自的 `timeout` 才是保護。
> * ⚠️ `calm_s` **不能跨組比**：對照組跑在低通修好之前，兩個劑量跑在之後，定義不同。
>   `chatter_probe` 的「連續站定」那一列才是三組可比的。
>
> ---


> # ⚠️⚠️⚠️ 2026-09-06 —— 質心隨機化每次 reset 都會累加。這推翻了昨天大部分的結論
>
> **先讀這一段。下面 09-05 那兩段的「重心太後」判斷，可能整個是這個 bug 造成的假象。**
>
> ## 一句話
>
> `com_displacement` 不是「每個回合重抽一次重心」，是「**每次 reset 在上一次的結果上再疊一個**」。
> 質心會隨機漫步，而且**跌得越多走得越遠**（跌倒→reset→質心再偏→更快跌倒，正回饋）。
>
> 完整證據與損害清單：`logs/stages/2026-09-06_com_randomisation_bug/README.md`（worktree 外）。
>
> ## 實測，不是推論
>
> `scripts/track2_com_drift_probe.py`（新工具）把事件釘在已知值、反覆 reset、直接讀
> `root_physx_view.get_coms()`：
>
> ```
> 釘在 +10 mm，reset 六次        測得 +60.000 mm     （精確線性，沒有模糊空間）
> 修好之後，同樣六次              測得 +10.000 mm
>
> 不釘住、維持 Mass task 的隨機化，只跑 40 次 reset，八個環境跑到（事件座標 mm）：
>   -60.2  -46.8  -66.5  +6.9  +258.3  -57.3  -118.7  +55.2
> 乘 0.431 才是全身重心位移。對照：這台機器人後方餘裕只有 23.4 mm
> ```
>
> ## 怎麼抓到的：靠同一個檔案裡兄弟函式寫法不一致，不是靠數字
>
> ```
> randomize_rigid_body_mass         先寫回 default_mass 再套用      OK
> randomize_actuator_gains          先寫回 default_joint_stiffness  OK
> randomize_joint_parameters        用 default_joint_friction_coeff OK
> randomize_friction_restitution_*  用 `=` 絕對指派                 OK
> randomize_torque_derate           快取 nominal 再乘（本專案自己寫的）OK
> randomize_com_and_track           `+=` 在當前值上，沒有任何歸零    BUG
> ```
>
> 一個檔案裡兩種寫法，其中一種一定錯。stock IsaacLab 的 docstring 自己也警告
> 「建議只在初始化時用」，但它被掛在 `mode="reset"`。**只有質心這一個有問題，其他全部審過了。**
>
> ## 誰被污染，多重
>
> 污染 = 每次步長 × reset 次數，而兩項在 800 g 那台上同時變大：
>
> ```
>                          每次 reset 全身 sd   reset 次數   累積全身 sd
> 356 g 舊 task 的量測           1.01 mm          約 3          1.75 mm   可忽略
> 356 g 舊 task 的訓練           1.01 mm          約 120       11.1  mm   偏大但活得下來
> 800 g Mass task 的量測         4.63 mm          約 4.8       10.1  mm   已是餘裕一半
> 800 g Mass task 的訓練         4.63 mm          約 1320     168.2  mm   完全報廢
> ```
>
> ### 直接作廢
>
> * **2026-09-04 與 2026-09-05 的兩張重心掃描表**（`--com` 釘住那種）。釘住＝線性暴走，
>   而且暴走速度跟「這個 env 跌了幾次」綁在一起 ——**處理強度取決於反應**，最糟的一種混淆，
>   連方向都不保證還對。要重測。
>
> ### 需要重新解讀
>
> * **Mass 那趟訓練失敗**（平均回合長度 45.46，對照 356 g 的 415–620）。這個 bug 足以單獨解釋。
> * **雙峰的站立結果**（43% 一秒內死、57% 站滿 20 秒）。正回饋本來就會產生雙峰。
> * **操作者的「大部分往後倒」**。漫步本身沒方向偏好（帶子對稱），但往前偏的活得比往後偏的久，
>   所以**看到的跌倒會不成比例地偏往後**。「模擬重心還是太後」可能是這個造成的假象，
>   而不是名目重心真的太後。**在重測之前不要據此改 URDF。**
> * **「還有些往左往右倒」**：`com_range_yz` 一樣在漫步，橫向同機制。
>
> ### 沒事，仍然成立
>
> ```
> 356 g「30720 機器人秒零跌倒」   零跌倒＝都撐到 20 秒上限＝每 env 只 reset 約 3 次，可忽略
> 靜態力矩表 static_hold.py       純 URDF ＋ 規格書算術，沒跑模擬
> 腿的慣量帳                      同上
> BOM 與 800 g 質量修正本身        與這個 bug 無關
> 橫向力臂 17.36 mm / 94.6% 天花板 幾何 ＋ 規格書，不受影響
> ```
>
> ## 連帶傷害：critic 拿到的重心位移是假的
>
> 事件最後一行寫的是「**這次抽到的樣本**」（`env._com_displacement = rand_samples`），
> 但機器人實際偏移是**歷來樣本的總和**。所以 critic 被告知的和實際的是兩回事 ——
> 走了 40 步實際偏 258 mm 的那個 env，critic 看到的還是最後一步的 ±18.6 mm。
> **特權資訊的用途正是解釋「為什麼這個 env 比較差」，它剛好在最需要的時候給錯答案。**
> 修好後兩者一致。
>
> ## 修法（已做，四道 gate 全過）
>
> 新函式 `randomize_com_absolute_and_track`：第一次呼叫（初始 reset，此時還沒被改過）快取
> `env._default_coms`，之後一律寫 `default + sample`。分佈一樣、追蹤緩衝一樣，只是沒有記憶。
>
> 新 task **`PLEN-Track3-Stand-MassFix-v0`** ＝ `PLEN-Track3-Stand-Mass-v0` 只換這個函式，
> 其他一個字沒動。所以兩者對比是**單變數**，直接回答「Mass 那台站不住是質量還是 bug」。
>
> **舊 task 故意留著舊行為**，讓所有歸檔數字可重現。要不要一併修掉是操作者的決定。
>
> ```
> 動到的檔案（全部 additive，主線 tasks/direct/plen_issac 一個字沒動）
>   mdp/events.py            + randomize_com_absolute_and_track
>   mdp/__init__.py          + 匯出
>   plen_track2_env_cfg.py   + PlenTrack3StandMassFixEnvCfg
>   __init__.py              + PLEN-Track3-Stand-MassFix-v0
>   scripts/track2_com_drift_probe.py   新工具
>
> 之後又加的（寬帶子實驗，見下面）
>   plen_track2_env_cfg.py   + PlenTrack3StandMassWideEnvCfg
>   __init__.py              + PLEN-Track3-Stand-MassWide-v0
> ```
>
> ## ⚠️ 最重要的一格：2×2 顯示壞掉的是「量測」，不是訓練也不是質量
>
> 43.1% 那個崩潰，是訓練被 bug 毀了、還是量測被 bug 毀了？兩者會給出一樣的數字。
> 同一支 `track2_standtime.py`、512 envs × 3 回合、seed 0、推力全關，只有質心事件不同：
>
> ```
>                                  用有 bug 的量測      用修好的量測
> 有 bug 訓練的（昨天的 mass）        43.1% 跌            5.0% 跌
>                                     中位 0.33 s         中位 14.84 s
> 修好訓練的（今天的 massfix）        47.9% 跌            7.8% 跌
>                                     中位 0.38 s         中位 10.47 s
> ```
>
> **看列（量測）差 6–9 倍。看行（訓練）幾乎沒差，方向還反過來。**
>
> 1. **昨天那顆 `model_2499` 一直都是好的。** 一個位元沒改，換正確的探針就是 5.0% 跌、
>    中位 14.84 秒。探針在量的過程中把質心一路推走，量到最後量的是自己造成的破壞。
> 2. **重訓不是必要的。** 昨晚整套「MG90S 撐不住 800 g、靜態餘裕沒了、43% 一秒內倒」
>    是在解釋一個不存在的現象。
> 3. **在 bug 底下訓練反而略好**（5.0 對 7.8）—— 那個隨機漫步等於意外的超大幅域隨機化。
>    **只是提示不是結論**（各一顆 seed；「跟失敗相關的漫步」≠「乾淨的寬帶子」）。
>    為此另開了 `PLEN-Track3-Stand-MassWide-v0`，帶子寬 3 倍，測這件事。
>
> ## 重訓本身的結果（仍然有用：它是乾淨帶子上的新基準）
>
> ```
> run    logs/rsl_rl/plen_teacher/2026-09-06_03-07-25_massfix/model_2499.pt
> task   PLEN-Track3-Stand-MassFix-v0   4096 envs、2500 迭代、seed 0、從零訓練
> 訓練   3h24m（03:07:21 -> 06:31:34）、rc=0、零 Traceback
> 歸檔   logs/stages/2026-09-06_com_randomisation_bug/（README 有全部表格）
> ```
>
> ### 站立時間，推力全關 —— 最重要的一格
>
> ```
>                        跌倒次數   撐滿20秒   跌倒佔回合   跌倒時間中位
> 800 g  有 bug            1062      1404       43.1%        0.33 s
> 800 g  修好               121      1421        7.8%       10.47 s
> 356 g  對照（舊）            0      1536        0.0%          --
> ```
>
> **跌倒比例掉 5.5 倍，中位撐住時間漲 32 倍，雙峰不見了**（p10 2.66 / p25 5.05 / 中位 10.47 /
> p75 15.83 / p90 18.69 是連續分布）。實機同條件中位 2.77 秒，所以模擬又變回「比實機好太多」——
> **昨天那個「模擬倒得比實機快 8 倍」是 bug 造成的假象。**
>
> ### 推力存活（窗 3 秒）與訓練曲線
>
> ```
>                     ALL      dv<=0.28        平均回合長度 iter300 / 收尾
> 800 g  有 bug      34.3%      85.0%              63.7 / 45.5   （整趟最高 126.8）
> 800 g  修好        54.7%      93.1%            ~1008 / 536.9
> 356 g  對照（舊）  80.1%     100.0%            1217.7 / 619.8
> ```
>
> ⚠️ **不要說「800 g 比 356 g 難」**：54.7 是在 ±8 mm 全身帶子上量的，80.1 是在 ±1.75 mm 上量的
> （舊 task 只打 `torso`）。**帶寬差 4.6 倍，那個差距混了質量和隨機化強度兩件事。**
> 要乾淨比質量，兩邊得同帶寬，目前沒有這種量測。
>
> ### 離地高度：2026-09-04 的撤回仍然成立
>
> ```
>                     356 g（舊）   800 g 有 bug   800 g 修好
> 回合重置次數           116           835           175
> 離地中位              1.2 mm        3.0 mm        1.3 mm
> ```
>
> 有 bug 那趟的 3.0 mm 是「倒下時腳離地多高」。修好之後 1.3 mm，跟 356 g 一樣。
> **模擬的 Stand 策略本來就沒有真正的懸空期，這點沒變。**
> 順帶：離地 171 次/分鐘（356 g 是 120），`n_touchdown` 收在 9.15 —— **溜冰式碎步還在，修 bug 沒修掉它。**
>
> ### 重心前後掃描（這次才有意義）
>
> ```
> 全身重心 x        跌倒%    在訓練分布內？
>  -17.8 mm 後緣    21.4%     是
>  -13.8 mm          6.7%     是
>   -9.8 mm 名目     2.7%     是
>   -5.8 mm          2.6%     是
>   -1.7 mm 前緣     9.3%     是
>   +6.3 mm         93.4%     否 <- 分布違反，不能拿來說「往前移不好」
>  +14.3 mm        100.0%     否 <- 同上
> ```
>
> **這張表後來被加寬帶子的版本取代了（下一節），因為 +6.3 / +14.3 兩格在這裡讀不了。**
> 結論見下一節。
>
> ### 昨天的結論現在怎麼算
>
> ```
> 「MG90S 撐不住 800 g，所以 43% 一秒內倒」   推翻。43% 是 bug
> 「模擬的重心比實機還後」                     未證實。名目就在最低點附近
> 「質量修正讓機器人站不住」                   推翻。而且連重訓都不需要，見 2×2
> 「800 g 比 356 g 難」                        未證實。帶寬差 4.6 倍，混了兩件事
> 「往後倒比往前倒糟」                         成立，且現在有乾淨證據（2.3 倍）
> 「模擬 Stand 策略沒有真正懸空期」            成立（1.3 對 1.2 mm）
> 「橫向力臂 94.6% 天花板 = 接不了步」          不受影響（純幾何 ＋ 規格書）
> ```
>
>
> ## 加寬帶子：假說否定，但掃描終於全部可讀
>
> `PLEN-Track3-Stand-MassWide-v0` ＝ `MassFix` 只把 `com_range_x` ±0.0186 加寬到 ±0.0558
> （全身 ±8 → ±24 mm），其他不動。1800 迭代、07:38:46 → 10:07:40、rc=0、零 Traceback。
> 歸檔 `logs/stages/2026-09-06_com_randomisation_bug/`（第 11 節）。
>
> ### 寬帶子沒有比較好 —— 假說測了，否定了
>
> 兩顆都取 **iteration 1800**、都在**同一個評估條件**（標準 ±8 mm）上量：
>
> ```
> 訓練帶寬          跌倒佔回合   跌倒中位     n
> ±24 mm (Wide)       8.1%       9.37 s     1544
>  ±8 mm (Fix)        8.7%       9.16 s     1547
> ```
>
> **差 0.6 點 = 0.60 個標準誤。沒有差異。** 所以 2×2 那個「bug 底下訓練反而好」的提示
> **不是「寬隨機化比較好」**，那 2.8 點多半是 run-to-run 雜訊。
> （參照：`MassFix` 自己 iteration 2499 是 7.8%、1800 是 8.7%，同策略同探針差 0.9 點。）
>
> ### 重心掃描，七個點全部在分布內
>
> ```
> 全身重心 x      離名目多遠   Wide 跌倒%   Fix 跌倒%   Fix 那格能讀嗎
>  -17.8 mm        -8.0 mm      20.4%       21.4%     可以
>  -13.8 mm        -4.0 mm       8.5%        6.7%     可以
>   -9.8 mm 名目     0.0 mm       4.4%        2.7%     可以
>   -5.8 mm        +4.0 mm       4.6%        2.6%     可以
>   -1.7 mm        +8.0 mm       4.1%        9.3%     可以
>   +6.3 mm       +16.1 mm      25.6%       93.4%     不行（分布外）
>  +14.3 mm       +24.1 mm      93.4%      100.0%     不行（分布外，且在 Wide 的帶緣上）
> ```
>
> 1. **+6.3 那格 93.4% → 25.6%**：昨晚標「不能讀」是對的，大部分崩潰是「沒學過」。
>    **但 25.6% 仍遠高於中間的 4.1–4.6%，所以往前移到 +6 mm 真的有物理代價。**
> 2. **往後比往前糟，用 Wide 量更明顯**：離名目一樣遠 ±8 mm、兩側曝光一樣，
>    **後方 20.4% 對前方 4.1%，後方糟 5 倍**（窄帶子那顆是 2.3 倍）。
>    這是這個結論第一次站在「兩側都在分布內」的量測上。
> 3. **可站窗口約 −14 到 +2 mm，平底在 −9.8 .. −1.7。**
>    **名目 −9.76 落在窗口裡，但偏後三分之一，離平底中心約 4 mm。**
>
> ### 所以「模擬的重心還是太後」的最終答案
>
> **大致沒有，但有一點（約 4 mm）。** 不是操作者當初看到的「整條偏後、大部分往後倒」——
> 那是質心漫步造成的。**4 mm 小於 `BOM.md` 裡那些沒驗證假設各自值的 1–3 mm 的總和**，
> 所以「要不要改 URDF」現在的答案是**不急，而且改了也未必量得出來**。
>
> ### ⚠️ 沒有 GUI 判決
>
> 操作者當晚在睡覺、明確說不用開 GUI。**上面全部是純量，這專案的眼睛推翻過純量六次。**
>
> ```bash
> DISPLAY=:0 python -u scripts/track2_play_stand.py --num_envs 16 \
>   --task PLEN-Track3-Stand-MassFix-v0 \
>   --checkpoint $PWD/logs/rsl_rl/plen_teacher/2026-09-06_03-07-25_massfix/model_2499.pt
> ```
>
>
> ## 操作者要決定的兩件事
>
> 1. **舊 task 要不要也修掉。** 修了，所有歸檔數字不再可重現；不修，舊 task 永遠帶著這個 bug，
>    而且下一個人很可能踩到。**這是取捨不是技術問題，所以留給你決定。**
>    目前只有 `MassFix` / `MassWide` 兩個新 task 是乾淨的。
> 2. **要不要把 `MassWide` 或 `MassFix` 升為冠軍。** 兩顆都還沒有 GUI 判決。
>
> ## 下一個 agent 的第一件事
>
> 1. **先開 GUI 給操作者看**，這專案的規矩是眼睛推翻純量，已經翻過六次。
> 2. **不要拿 2026-09-04/05 任何重心結論做決定。** 兩張掃描表都髒了，已在上面標示。
> 3. **接步（往左往右倒、推了不接步）現在沒有模擬證據支持了。** 昨天把它歸因給
>    MG90S 的橫向力矩天花板，但那批現象是質心漫步造成的（`com_range_yz` 也在漫步）。
>    94.6% 那個算式本身不受影響（純幾何 ＋ 規格書），**但接步的問題要重新量，不要直接沿用**。
> 4. **真正的 sim2real gap 回到原本的樣子了**：模擬中位 >20 秒（右設限），實機中位 2.77 秒。
>    「模擬倒得比實機快」是 bug 造成的假象，已作廢。
> 5. 尺量那三項（實機重心、單顆 MG90S、配重位置）操作者回報**量不到**，所以改用掃描。
>    掃描已經跑了（見上），結論是名目重心並沒有明顯偏後。
>
> ---


> # ⚠️⚠️ 2026-09-05 21:00 — 質量修正版訓練完了，操作者看過 GUI，判決是「模擬的重心還是太後」
>
> **先讀這一段。下面 16:36 那段講的東西已經做完了，結果和它的預期不一樣。**
>
> ## 一、今晚做完的事
>
> ```
> run        logs/rsl_rl/plen_teacher/2026-09-05_16-36-14_mass/model_2499.pt
> task       PLEN-Track3-Stand-Mass-v0   4096 envs、2500 迭代、seed 0、從零訓練
> 訓練       3h37m、rc=0、零 Traceback
> 三項量測   全部跑完
> 完整歸檔   logs/stages/2026-09-05_mass_corrected_robot/   (README 有全部表格)
>            logs/stages/2026-09-05_leg_inertia_budget/     (腿的慣量帳)
> ```
>
> **結果（不要跟 356 g 那台比策略好壞，這是兩台機器人）：**
>
> ```
>                          800 g 質量修正版      356 g 對照
> 站立，推力全關            43% 的回合 1 秒內倒    30720 機器人秒零跌倒
>                          57% 站滿 20 秒上限
> 推力存活（窗 3 秒）ALL    34.3%                 80.1%
>                dv<=0.28   85.0%                100.0%
> 訓練平均回合長度          45.46                 415–620（六趟）
> ```
>
> **形狀是雙峰的**：43% 一秒內死、57% 站好站滿，中間幾乎沒東西。重置時**沒有姿勢隨機化**，
> 所以生死只由重置抽到的域隨機化參數決定。
>
> ## 二、操作者的 GUI 判決 —— 這是判決，不是意見
>
> > 確實大部分都是重心太後所以完全撐不住，但**實機有配重後站著沒人碰是不至於整個往後倒**。
> > 有些有嘗試用手與腳來調整姿勢站穩，**但推了就仍然沒接步**。可能是模擬的重心還是太後。
> > BTW **還有些是往左往右倒**
>
> ## 三、這其實是兩個獨立的問題，別當成一個
>
> ### 問題 A：往後倒 = 模擬的前後重心比實機還後（模型誤差）
>
> **重心後移完全來自 `battery` 那一顆剛體。** 它 205 g、在 x = −41.24 mm，
> 自己貢獻 −8457 g·mm，而全身總力矩才 −7807 g·mm ——
> **除了它以外的所有東西加起來是淨往前的。**
>
> 那 205 g 裡 70 g 是真電池（位置沒動過），**115 g 是「後方電子堆疊」，是本專案最沒根據的數字**：
> `BOM.md` 的 236 g 電子是**減法**算的（800−356−74−120−14），逐項估算只有 165 g，
> **中間 71 g 沒有出處，全被塞進這個類別。**
>
> 每個未經驗證的假設值多少毫米（`logs/stages/2026-09-05_mass_corrected_robot/com_sensitivity.py`）：
>
> ```
> 後方堆疊 115 -> 95 / 75 / 44 g          重心 +0.79 / +1.57 / +2.79 mm
> 配重位置 x 24 -> 30 / 40 / 50 / 60 mm   重心 +0.56 / +1.48 / +2.41 / +3.33 mm
> 配重再加 20 / 40 g                      重心 +0.84 / +1.69 mm
> 線材 102 g 從「按質量比例攤」改成攤到腿上（搬 40 g）  重心 +1.93 mm
> ```
>
> **每項單獨只值 1–3 mm，靠猜湊不出來。必須量。**
>
> 另外 `com_displacement` 隨機化 ±8 mm 是**以 −9.76 mm 為中心**的，
> 也就是 −17.8 .. −1.8 mm ——**整條帶子都偏後**。上一個 session 用隨機化繞過「不知道堆疊在哪」，
> 但把帶子的中心點放在一個沒驗證過的估計上，等於把偏差乘以整條帶。
>
> ### 問題 B：往左往右倒、推了不接步 = 髖滾轉的橫向力矩不夠（硬體極限，前後重心救不了）
>
> 髖滾轉力臂是**橫向**的，跟前後重心**完全無關**。體重壓上單腿、重心從中線移到支撐腳上方的過程：
>
> ```
> 重心 y (mm)   力臂 mm   佔可用力矩 (derate 0.8)   (derate 1.0)
>     0.00       17.36         94.6%                 75.7%   <- 轉移剛開始，最吃力
>    -8.00        9.36         51.0%                 40.8%
>   -17.36        0.00          0.0%                  0.0%   <- 重心到支撐髖正下方
> ```
>
> **穩態單腳站立幾乎不用力矩；吃力的是「開始轉移」那一瞬間，要 94.6%。**
> 接步必須通過它，而通過它不只要撐住還要**加速**——沒有力矩可以拿來加速了。
> 這同時解釋往左往右倒與推了不接步。**把重心往前移完全修不到這一項**（兩欄的 94.6% 一模一樣）。
>
> ## 四、下一個 agent 的順序
>
> ### 1. 先跟操作者要三個量測（一把尺、五分鐘，取代所有猜測）
>
> ```
> [ ] 重心位置：把機器人放在左右向直邊上前後移到剛好平衡，
>     量那根邊到「踝俯仰軸」的水平距離，往前為正。
>     模型現在宣稱重心在髖俯仰軸後方 12.66 mm。
> [ ] 單顆 MG90S 秤重（15 g 純屬假設，腿上 6 顆，整張慣量表掛在它身上）
> [ ] 配重的實際質量，以及它中心到踝軸的水平距離
> ```
>
> `BOM.md` 第 7 節本來就把這些列為待辦，並說後方堆疊位置是「唯一的擋路石」。那句話仍然對。
>
> ### 2. 有量測之後才改 `make_urdf_m.py`，改完重建 USD、重訓
>
> 改法：用量到的重心當**目標**，反推後方堆疊的位置/質量，而不是繼續猜。
> 同時把 `com_range` 的**中心**移到量到的位置，帶寬縮到反映真實不確定度（不要再用 ±8 mm 蓋全部）。
> 順手修掉線材 102 g 的分配方式（現在是「按既有質量比例攤」，結構性偏後）。
>
> ### 3. 一個已經寫好、被操作者叫停的長跑實驗（要跑就直接跑）
>
> ```
> /home/dynamix/.claude/jobs/d86073fa/tmp/com_sweep_mass.sh
> ```
>
> 把 `com_displacement` 釘在 5 個前後位置（整機重心 −17.8 / −9.8 / −1.8 / +6.3 / +14.3 mm），
> **推力全關**，量各自的跌倒率，找出「不再往後倒」的位置。
> 這會把操作者的「還是太後」換算成毫米，可以直接跟尺量的結果對照。
> 一點約 15 分鐘，五點約 75 分鐘，不用訓練。
>
> **但要知道它的限制**：策略是在偏後的帶子上訓練的，把重心釘到 +6 mm 已經超出訓練分布，
> 掉下去是分布違反不是難度。它能回答「方向對不對」，不能當成新基準。
>
> 為了跑它，`scripts/track2_standtime.py` **已經加了 `--com X Y Z`**（照抄 survival_probe 的實作，
> 預設 None＝維持原本行為，不影響任何既有量測）。這是今晚唯一動到的 worktree 檔案。
>
> ### 4. 問題 B（橫向力矩）目前沒有軟體解，先別花 GPU
>
> 94.6% 是硬體算出來的。能動的只有：縮小站距（減小橫向力臂）、
> 換扭力更大的舵機、或接受機器人不做接步。**在有人決定之前不要為它安排重訓。**
>
> ## 五、把我今晚講錯的兩件事記下來，別再照抄
>
> 1. **「靜態力矩天花板解釋了 43% 的瞬間跌倒」是錯的。** 把重置抽樣空間跑一遍，
>    靜態上真的做不到的只有髖俯仰 3.6%、髖滾轉 0.0%。正確說法是**餘裕從 2.4 倍變成幾乎沒有**，
>    動態需求疊上去才爆。
> 2. **那個 94.6% 原本被我標成「單腳支撐」，標錯了。** 正確是「體重壓在一條腿上、
>    而重心還在中線」的**轉移瞬間**。穩態單腳站立需要的滾轉力矩接近 0。
> 3. **`track2_standtime.py` 印的結論句會說反話**：它的判斷式沒有「模擬倒得比實機更快」這個分支，
>    0.33 秒對實機 2.77 秒照樣印「SIM FALLS ON A SIMILAR TIMESCALE」。**看分位數，不要看那句。**
>    而且中位數只算有倒的那些，撐滿上限的是右設限另外計數 —— 分布可能雙峰，只看中位會瞎。
> 4. **離地高度 1.2 → 3.0 mm 這格被污染，不要單獨引用。** 回合重置從 116 變 835（7.2 倍），
>    而 `track2_flight_phase.py` 沒有排除「正在倒下」產生的離地（最大值 48.6 mm ＝ 翻倒）。
> 5. **腿的慣量比不是 2.94。** 那是重量比。抬腳關節繞自己軸的慣量是 **4.6–6.4 倍**，
>    加速度只剩 **16–22%**，不是 34%（34% 只在髖偏航那一列成立）。
>    而且 URDF 關節名比解剖位置晚一節：`r_thigh_r_knee` 其實是**髖俯仰**。
>    詳見 `logs/stages/2026-09-05_leg_inertia_budget/`。
>
> ---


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
