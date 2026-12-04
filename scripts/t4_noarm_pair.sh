#!/bin/bash
# Two NoArm fine-tunes from lcp_lat model_18249, run back to back (2026-11-25, operator: "兩組都跑"):
#   na_plain  -- arms+head removed, rewards unchanged (LCP runner)
#   na_clear  -- arms+head removed + lowest-corner clearance 20 mm x12, NO scuff penalty
# Each with auto-resume after host OOM kills (push ramp 0.5->1 over 500 it, re-based on resume),
# 2000 it, then t4_leg_eval + t4_hiproll_probe on the +1000 and last checkpoints.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; BASE=18249; END=20249; BASERUN=2026-11-23_18-02-46_t4_teacher_lcp_lat
latest() {  # newest checkpoint across this variant's attempts, else the base
  { echo "$BASE $BASERUN"
    for r in $T/*_t4_${P}_a*; do for m in $r/model_*.pt; do [ -f "$m" ] && echo "$(basename $m .pt | cut -d_ -f2) $(basename $r)"; done; done; } | sort -n | tail -1; }
run_variant() {
  P=$1; TASK=$2
  log "START $P task $TASK from $BASERUN/model_$BASE"
  for att in 1 2 3 4 5 6 7 8; do
    read IT SRC <<< "$(latest)"
    [ "$IT" -ge $((END - 1)) ] && break
    DONE=$((IT - BASE)); LEFT=$((END - IT))
    PS=$(python3 -c "print(min(1.0, 0.5 + 0.5*$DONE/500))"); PI=$(( 500 - DONE > 1 ? 500 - DONE : 1 ))
    RUN=t4_${P}_a$att
    log "ATTEMPT $P $att $RUN from $SRC/model_$IT for $LEFT it (push $PS, ramp $PI)"
    timeout -s INT -k 120 20000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
        --num_envs 4096 --max_iterations $LEFT --seed $((40 + att)) --run_name $RUN --resume --load_run $SRC --checkpoint model_$IT.pt \
        env.push_curriculum_start=$PS env.push_curriculum_iters=$PI > logs/t4/teacher_$RUN.log 2>&1
    rc=$?
    pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
    log "ATTEMPT $P $att rc=$rc $(grep -a 'Learning iteration' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ') $(grep -a 'Mean episode length' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
  done
  read IT SRC <<< "$(latest)"; CK=$T/$SRC/model_$IT.pt
  log "END $P last=$CK"
  M=$(ls $T/*_t4_${P}_a*/model_19250.pt 2>/dev/null | head -1)
  for C in $M $CK; do
    [ -f "$C" ] || continue
    I=$(basename $C .pt | cut -d_ -f2); tag=${P}_$I
    timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
    log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-300)"
    pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
    timeout -k 10 900 python -u scripts/t4_hiproll_probe.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/hiproll_$tag.log 2>&1
    log "HIPROLL $tag rc=$? $(grep -a '^\[HIPROLL\]' logs/t4/legs/hiproll_$tag.log | cut -c1-300)"
    pkill -f "^python -u scripts/t4_hiproll_probe.py" 2>/dev/null; sleep 5
  done
  log "DONE $P"
}
run_variant na_plain PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-v0
run_variant na_clear PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-Clear-v0
log "NOARM PAIR DONE"
