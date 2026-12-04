#!/bin/bash
# 2026-12-05: intermediate checkpoints of each queued candidate -> board bundle (S runner, ph015, yaw25)
# + MuJoCo knife at half servo speed (omega0 1.5) and at the steplat fit (3), 18 s walk. Adjacent
# checkpoints differ a lot (Q), so the final one alone is not enough.  Args: K TASKSUFFIX GAITP ...
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4; cd $W; source scripts/isaac_env.sh >/dev/null 2>&1
MJ=/home/dynamix/venvs/mj/bin/python; S0=deploy/plen_t4_noarm_ws_S_15244_ph015_yaw25; OUT=logs/t4/knife_watch.log; T=logs/rsl_rl/plen_t4_teacher
T0=$(date +%s)
while [ $# -ge 3 ]; do K=$1 TS=$2 GP=$3; shift 3
  while :; do R=$(ls -td $T/*_t4_ws_$K 2>/dev/null | head -1)
    [ -n "$R" ] && [ $(stat -c %Y $R) -ge $T0 ] && ls $R/model_*.pt >/dev/null 2>&1 && break
    systemctl --user is-active --quiet t4-v || exit 0; sleep 120; done
  first=$(ls $R/model_*.pt | sort -V | head -1 | sed 's/.*model_\([0-9]*\).pt/\1/')
  for off in 300 600 900; do it=$((first + off))
    while [ ! -f $R/model_$it.pt ]; do
      systemctl --user is-active --quiet t4-v || exit 0
      ls -td $T/*_t4_ws_* | head -1 | grep -q "_t4_ws_$K\$" || continue 3
      sleep 120; done
    sleep 20; B=plen_t4_noarm_ws_${K}_${it}; BY=deploy/${B}_ph015_yaw25
    nice -n 5 python -u scripts/t4_hist_bundle_cpu.py --ckpt $R/model_$it.pt --ref-bundle deploy/plen_t4_noarm_nar_7849 --name $B \
       --task PLEN-Track4-Walk-$TS-LCP-Hist-NoArm-v0 --env-cfg PlenTrack4Walk${TS}HistNoArmEnvCfg --delay-ms 20 60 --gait-period $GP > logs/t4/bundles/$B.out 2>&1
    [ -f deploy/$B/policy_fp32.onnx ] || { echo "$(date '+%m-%d %H:%M') $K $it BUNDLE FAILED" >> $OUT; continue; }
    rm -rf deploy/${B}_ph015_yaw25; cp -r deploy/$B $BY; rm -rf deploy/${B}_ph015_yaw25/__pycache__; cp $S0/pi5_run.py $S0/START_PHASE $S0/YAW_CLAMP $BY/
    P=$(cd $BY && python -u pi5_run.py --parity 2>&1 | grep -a "PARITY\] PASS\|FAIL" | tail -1)
    K15=$(KNIFE_WALK_S=18 KNIFE_STALL=0.20 KNIFE_OMEGA0=1.5 nice -n 10 $MJ scripts/mujoco/knife_grid.py $BY --mc 48 --jobs 6 \
       --out /mnt/windows-d/track4_logs/mujoco/knife_loaded/s0.20_w1.5_walk18/$(basename $BY) | grep "MC 48" | sed 's/.*cells: //')
    K3=$(KNIFE_WALK_S=18 nice -n 10 $MJ scripts/mujoco/knife_grid.py $BY --mc 48 --jobs 6 \
       --out /mnt/windows-d/track4_logs/mujoco/knife_w3_walk18/$(basename $BY) | grep "MC 48" | sed 's/.*cells: //')
    echo "$(date '+%m-%d %H:%M') $K $it parity=[$P] w1.5: $K15 | w3: $K3" >> $OUT
  done
done
