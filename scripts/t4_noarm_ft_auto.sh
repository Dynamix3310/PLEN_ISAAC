#!/bin/bash
# NoArm-Lift fine-tune with AUTO-RESUME after host OOM kills (2026-11-25: killed twice, 15:41 and 15:48,
# by the global OOM killer while VS Code + Chrome filled RAM and swap). Each attempt resumes from the
# newest checkpoint of any t4_noarm_lift_ft* run; the push ramp (0.5 -> 1 over 500 it from 18249) is
# re-based to where that checkpoint sits. Up to 8 attempts, then evals.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-Lift-v0; END=20249; BASE=18249
T=logs/rsl_rl/plen_t4_teacher
latest() { for r in $T/*_t4_noarm_lift_ft*; do for m in $r/model_*.pt; do [ -f "$m" ] && echo "$(basename $m .pt | cut -d_ -f2) $(basename $r)"; done; done | sort -n | tail -1; }
for att in 11 12 13 14 15 16 17 18; do
  read IT SRC <<< "$(latest)"
  [ "$IT" -ge $((END - 1)) ] && break
  DONE=$((IT - BASE)); LEFT=$((END - IT))
  PS=$(python3 -c "print(min(1.0, 0.5 + 0.5*$DONE/500))"); PI=$(( 500 - DONE > 1 ? 500 - DONE : 1 ))
  RUN=t4_noarm_lift_fta$att
  log "ATTEMPT $att $RUN from $SRC/model_$IT for $LEFT it (push $PS, ramp $PI)"
  timeout -s INT -k 120 20000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs 4096 --max_iterations $LEFT --seed $att --run_name $RUN --resume --load_run $SRC --checkpoint model_$IT.pt \
      env.push_curriculum_start=$PS env.push_curriculum_iters=$PI > logs/t4/teacher_$RUN.log 2>&1
  rc=$?
  pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
  log "ATTEMPT $att rc=$rc $(grep -a 'Learning iteration' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ') $(grep -a 'Mean episode length' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
done
read IT SRC <<< "$(latest)"; R=$T/$SRC; CK=$R/model_$IT.pt
log "END noarm_lift last=$CK"
M=$(ls $T/*_t4_noarm_lift_ft*/model_19250.pt 2>/dev/null | head -1)
for C in $M $CK; do
  [ -f "$C" ] || continue
  I=$(basename $C .pt | cut -d_ -f2); tag=noarm_lift_$I
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
  timeout -k 10 900 python -u scripts/t4_hiproll_probe.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/hiproll_$tag.log 2>&1
  log "HIPROLL $tag rc=$? $(grep -a '^\[HIPROLL\]' logs/t4/legs/hiproll_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_hiproll_probe.py" 2>/dev/null; sleep 5
done
log "NOARM LIFT FT DONE"
