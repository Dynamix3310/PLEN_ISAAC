#!/bin/bash
# 2026-11-24 19:45 (operator: retrain per leg length FROM SCRATCH, done before 11-25 22:00).
# Onset scan (logs/t4/onset_scan.log) of the from-scratch Slow32 teacher: stepping by ~500 it,
# air-time / speed plateau by ~2000 it. So ITERS=4000 per variant, push ramp squeezed to 3000 it
# (last 1000 at full push), Weak + 40-90 ms latency (the deploy target), no LCP (fine-tune later).
# Each variant: train, then walk+shove eval at 1000/2000/3000/last.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ITERS=${ITERS:-4000}
mkdir -p logs/t4/legs
for V in ${VARIANTS:-Leg20 Ctl Leg10}; do
  TASK=PLEN-Track4-Walk-Slow32Weak-Lat-$V-v0; [ $V = Ctl ] && TASK=PLEN-Track4-Walk-Slow32Weak-Lat-v0
  RUN=t4_scratch_$V
  log "START $RUN task $TASK from scratch for $ITERS iterations"
  timeout -s INT -k 120 36000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs 4096 --max_iterations $ITERS --seed 1 --run_name $RUN \
      env.push_curriculum_iters=3000 > logs/t4/teacher_$RUN.log 2>&1
  rc=$?
  pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
  R=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_$RUN 2>/dev/null | tail -1)
  CK=$(ls $R/model_*.pt 2>/dev/null | sort -V | tail -1)
  log "END $RUN rc=$rc last=$CK $(grep -a 'Mean episode length' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
  for IT in 1000 2000 3000 last; do
    C=$R/model_$IT.pt; [ $IT = last ] && C=$CK
    [ -f "$C" ] || { log "EVAL ${V}_$IT: no checkpoint"; continue; }
    tag=scratch_${V}_$IT
    timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag \
        > logs/t4/legs/eval_$tag.log 2>&1
    log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-300)"
    pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
  done
done
log "SCRATCH CHAIN DONE"
