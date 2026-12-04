#!/bin/bash
# P1 of the third research memo (2026-11-27): 24-frame history actor vs ORACLE actor, both
# warm-started from nar model_7849 by scripts/t4_hist_surgery.py, same latency widening
# (40-90 -> 20-110 ms over RAMP it), LCP mean 0.01, push pinned. Gate: t4_hist_check.py must PASS.
# Then the fixed-latency sweep + walk/shove eval on both. Waits for the P0 sweep unit to finish.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/noarm_rebuild.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; BASE=7849; ITERS=${ITERS:-1200}; RAMP=${RAMP:-800}; END=$((BASE + ITERS))
SRC=$T/2026-11-26_16-07-47_t4_nar_a1/model_7849.pt
while systemctl --user is-active -q t4-latsweep; do sleep 60; done
killtrain() { for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 15; }

timeout -k 10 900 python -u scripts/t4_hist_check.py --headless --src $SRC --ckpt $T/2026-11-27_00-00-00_t4_ws_h24/model_7849.pt > logs/t4/hist_check_h24.log 2>&1
log "HISTCHECK h24 rc=$? $(grep -a '^\[CHECK\]' logs/t4/hist_check_h24.log | tr '\n' ' ' | cut -c1-600)"
pkill -f "^python -u scripts/t4_hist_check.py" 2>/dev/null; sleep 5
timeout -k 10 900 python -u scripts/t4_hist_check.py --headless --task PLEN-Track4-Walk-Slow32Weak-LCP-HistOracle-NoArm-v0 --src $SRC --ckpt $T/2026-11-27_00-00-00_t4_ws_oracle/model_7849.pt > logs/t4/hist_check_oracle.log 2>&1
log "HISTCHECK oracle rc=$? $(grep -a '^\[CHECK\]' logs/t4/hist_check_oracle.log | tr '\n' ' ' | cut -c1-600)"
pkill -f "^python -u scripts/t4_hist_check.py" 2>/dev/null; sleep 5
if grep -qa FAIL logs/t4/hist_check_h24.log logs/t4/hist_check_oracle.log || ! grep -qa "surgery PASS" logs/t4/hist_check_h24.log || ! grep -qa "surgery PASS" logs/t4/hist_check_oracle.log; then
  log "HISTCHECK FAILED -- not training"; exit 1
fi
[ -n "$CHECK_ONLY" ] && { log "HISTCHECK PASSED (check only, no training)"; exit 0; }

newest() {  # $1 = arm; prints "IT RUNDIR"
  { echo "$BASE 2026-11-27_00-00-00_t4_ws_$1"
    for r in $T/*_t4_hist_$1_a*; do for m in $r/model_*.pt; do [ -f "$m" ] && echo "$(basename $m .pt | cut -d_ -f2) $(basename $r)"; done; done; } | sort -n | tail -1; }
for arm in h24 oracle; do
  case $arm in h24) TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0;; oracle) TASK=PLEN-Track4-Walk-Slow32Weak-LCP-HistOracle-NoArm-v0;; esac
  log "HIST $arm start: $ITERS it from nar 7849, latency 40-90 -> 20-110 ms over $RAMP it"
  for att in 1 2 3 4 5 6; do
    read IT RSRC <<< "$(newest $arm)"; [ "$IT" -ge $((END - 1)) ] && break
    DONE=$((IT - BASE)); LS=$(python3 -c "print(min(1.0, $DONE/$RAMP))"); LI=$(( RAMP - DONE > 1 ? RAMP - DONE : 1 ))
    RUN=t4_hist_${arm}_a$att
    log "ATTEMPT hist_$arm $att from $RSRC@$IT (lat_start $LS over $LI)"
    timeout -s INT -k 120 90000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
        --num_envs 4096 --seed $((110 + att)) --run_name $RUN --max_iterations $((END - IT)) --resume --load_run $RSRC --checkpoint model_$IT.pt \
        env.push_curriculum_start=1.0 env.lat_curriculum_start=$LS env.lat_curriculum_iters=$LI.0 \
        agent.algorithm.lcp_coef=0.01 agent.algorithm.lcp_mode=mean > logs/t4/teacher_$RUN.log 2>&1
    rc=$?; killtrain
    log "ATTEMPT hist_$arm $att rc=$rc $(grep -a 'Learning iteration' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
    grep -qa Traceback logs/t4/teacher_$RUN.log && { log "TRACEBACK hist_$arm"; grep -a -A3 Traceback logs/t4/teacher_$RUN.log | tail -4 >> $CL; break; }
  done
done
for arm in h24 oracle; do
  case $arm in h24) TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0;; oracle) TASK=PLEN-Track4-Walk-Slow32Weak-LCP-HistOracle-NoArm-v0;; esac
  read IT RSRC <<< "$(newest $arm)"; C=$T/$RSRC/model_$IT.pt; tag=hist_${arm}_$IT
  timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/latsweep/sweep_$tag.log 2>&1
  log "SWEEP $tag rc=$? $(grep -a 'D90=' logs/t4/latsweep/sweep_$tag.log | tail -1)"
  pkill -f "^python -u scripts/t4_lat_sweep.py" 2>/dev/null; sleep 5
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag --hifi "transport_delay_range_ms=(40.0,90.0)" --set lat_curriculum_iters=0 > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-500)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
done
log "HIST AB DONE"
