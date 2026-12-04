#!/bin/bash
# Rebuild the whole 18249 lineage on the NO-ARM body (2026-11-25, operator: "那乾脆重新訓練一個",
# chose "照會走的路線重來"). Fine-tuning arms-on 18249 onto the 621 g body collapsed stepping.
#   S1 strong servo Slow32, from scratch to 8500  (push ramp 0 -> 1 over 6000 it, cfg default)
#   S2 weak servo  Slow32Weak, 8500 -> 11100      (push ramp 0 -> 1 over 2000 it, as slow32weak did)
#   S3 weak + 40-90 ms latency, LCP mean 0.01, push pinned 1.0, 11100 -> 15100
# Every stage auto-resumes after host OOM kills; the push ramp is re-based to the checkpoint.
# v2 (operator: "沒什麼進步就直接往下一階段"): a watcher runs scripts/t4_plateau.py on the live log every
# 5 min; once the stage is past MIN iterations, reward gained <3 % over the last 500 it vs the 500 before,
# and the policy steps (single_support/len >= 15e-5), it SIGINTs the trainer and the stage moves on.
# Backtest on the original slow32 log: stops at ~3500 instead of 8500.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/noarm_rebuild.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher
newest() {  # "<iter> <run>" newest checkpoint across runs matching prefix $1, else "$2 $3"
  { [ -n "$3" ] && echo "$2 $3"
    for r in $T/*_t4_${1}_a*; do for m in $r/model_*.pt; do [ -f "$m" ] && echo "$(basename $m .pt | cut -d_ -f2) $(basename $r)"; done; done; } | sort -n | tail -1; }
watch_plateau() {  # LOG S0 MIN FLAG -- background; SIGINT the trainer on plateau
  while sleep 300; do
    v=$(python3 scripts/t4_plateau.py $1 $2 $3 2>/dev/null)
    case "$v" in STOP*) log "PLATEAU $P $v"; touch $4
      tp() { ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'; }
      for p in $(tp); do kill -INT $p; done
      sleep 180; for p in $(tp); do kill -9 $p; done   # Isaac can hang on exit
      return;; esac
  done; }
# stage P TASK START_IT START_RUN END RAMP MIN EXTRA...   (START_RUN empty = from scratch)
stage() {
  P=$1; TASK=$2; S0=$3; SRUN=$4; END=$5; RAMP=$6; MIN=$7; shift 7; EXTRA="$*"; FLAG=logs/t4/noarm_plateau_$P
  log "STAGE $P task $TASK start ${SRUN:-scratch}@$S0 end $END ramp $RAMP $EXTRA"
  for att in 11 12 13 14 15 16 17 18 19 20; do
    read IT SRC <<< "$(newest $P $S0 $SRUN)"
    [ -n "$IT" ] && [ "$IT" -ge $((END - 1)) ] && break
    [ -f $FLAG ] && break
    RUN=t4_${P}_a$att
    if [ -z "$IT" ]; then
      ARGS="--max_iterations $END"; DONE=0
    else
      DONE=$((IT - S0)); ARGS="--max_iterations $((END - IT)) --resume --load_run $SRC --checkpoint model_$IT.pt"
    fi
    if [ "$RAMP" = "pin" ]; then PUSH="env.push_curriculum_start=1.0"
    else PS=$(python3 -c "print(min(1.0, $DONE/$RAMP))"); PI=$(( RAMP - DONE > 1 ? RAMP - DONE : 1 ))
         PUSH="env.push_curriculum_start=$PS env.push_curriculum_iters=$PI"; fi
    log "ATTEMPT $P $att $RUN from ${SRC:-scratch}@${IT:-0} ($PUSH)"
    timeout -s INT -k 120 90000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
        --num_envs 4096 --seed $((60 + att)) --run_name $RUN $ARGS $PUSH $EXTRA > logs/t4/teacher_$RUN.log 2>&1 &
    TP=$!; watch_plateau logs/t4/teacher_$RUN.log $S0 $MIN $FLAG & WP=$!
    wait $TP; rc=$?; kill $WP 2>/dev/null
    pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
    log "ATTEMPT $P $att rc=$rc $(grep -a 'Learning iteration' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ') len $(grep -a 'Mean episode length' logs/t4/teacher_$RUN.log | tail -1 | awk '{print $NF}')"
    grep -qa Traceback logs/t4/teacher_$RUN.log && { log "TRACEBACK in $RUN"; grep -a -A3 Traceback logs/t4/teacher_$RUN.log | tail -4 >> $CL; }
  done
  read IT SRC <<< "$(newest $P $S0 $SRUN)"
  [ "$IT" -ge $((END - 1)) ] || [ -f $FLAG ] || { log "STAGE $P FAILED at $IT"; exit 1; }
  LAST_IT=$IT; LAST_RUN=$SRC
  log "STAGE $P DONE $T/$SRC/model_$IT.pt"
}
evals() {  # P TASK checkpoint
  C=$3; I=$(basename $C .pt | cut -d_ -f2); tag=$1_$I
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $2 --checkpoint $C --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-400)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
  timeout -k 10 900 python -u scripts/t4_hiproll_probe.py --headless --task $2 --checkpoint $C --tag $tag > logs/t4/legs/hiproll_$tag.log 2>&1
  log "HIPROLL $tag rc=$? $(grep -a '^\[HIPROLL\]' logs/t4/legs/hiproll_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_hiproll_probe.py" 2>/dev/null; sleep 5
}
stage nas PLEN-Track4-Walk-Slow32-NoArm-v0 0 "" 8500 6000 1500
evals nas PLEN-Track4-Walk-Slow32-NoArm-v0 $T/$LAST_RUN/model_$LAST_IT.pt
stage naw PLEN-Track4-Walk-Slow32Weak-NoArm-v0 $LAST_IT $LAST_RUN $((LAST_IT + 2600)) 2000 2000
evals naw PLEN-Track4-Walk-Slow32Weak-NoArm-v0 $T/$LAST_RUN/model_$LAST_IT.pt
stage nal PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-v0 $LAST_IT $LAST_RUN $((LAST_IT + 4000)) pin 1500 agent.algorithm.lcp_coef=0.01 agent.algorithm.lcp_mode=mean
evals nal PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-v0 $T/$LAST_RUN/model_$LAST_IT.pt
log "NOARM REBUILD DONE"
