#!/bin/bash
# NoArm weak servo, latency RAMPED 17-28 ms -> 40-90 ms over 2000 it, from naw model_3850
# (operator 2026-11-26). LCP mean 0.01, push pinned 1.0, 4000 it cap. Auto-resume after OOM kills
# with both curricula re-based. Evals on +2000 and last.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/noarm_rebuild.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; TASK=PLEN-Track4-Walk-Slow32Weak-LCP-LatRamp-NoArm-v0
BASE=3850; END=7850; RAMP=2000
newest() { { echo "$BASE 2026-11-26_02-17-21_t4_naw_a11"
  for r in $T/*_t4_nar_a*; do for m in $r/model_*.pt; do [ -f "$m" ] && echo "$(basename $m .pt | cut -d_ -f2) $(basename $r)"; done; done; } | sort -n | tail -1; }
log "LATRAMP from naw 3850, ramp $RAMP it, cap $END"
for att in 1 2 3 4 5 6 7 8; do
  read IT SRC <<< "$(newest)"; [ "$IT" -ge $((END - 1)) ] && break
  DONE=$((IT - BASE)); LS=$(python3 -c "print(min(1.0, $DONE/$RAMP))"); LI=$(( RAMP - DONE > 1 ? RAMP - DONE : 1 ))
  RUN=t4_nar_a$att
  log "ATTEMPT nar $att from $SRC@$IT (lat_start $LS over $LI)"
  timeout -s INT -k 120 90000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs 4096 --seed $((90 + att)) --run_name $RUN --max_iterations $((END - IT)) --resume --load_run $SRC --checkpoint model_$IT.pt \
      env.push_curriculum_start=1.0 env.lat_curriculum_start=$LS env.lat_curriculum_iters=$LI.0 \
      agent.algorithm.lcp_coef=0.01 agent.algorithm.lcp_mode=mean > logs/t4/teacher_$RUN.log 2>&1
  rc=$?
  for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 15
  log "ATTEMPT nar $att rc=$rc $(grep -a 'Learning iteration' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
  grep -qa Traceback logs/t4/teacher_$RUN.log && { log "TRACEBACK nar"; grep -a -A3 Traceback logs/t4/teacher_$RUN.log | tail -4 >> $CL; break; }
done
read IT SRC <<< "$(newest)"; LAST=$T/$SRC/model_$IT.pt
M=$(ls $T/*_t4_nar_a*/model_5850.pt 2>/dev/null | head -1)
for C in $M $LAST; do
  [ -f "$C" ] || continue; I=$(basename $C .pt | cut -d_ -f2); tag=nar_$I
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-v0 --checkpoint $C --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-500)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
done
log "NOARM LATRAMP DONE"
