#!/bin/bash
# Track 4 longer-leg night study (operator 2026-11-24 ~02:00, until 08:00): fine-tune model_18249
# (LCP lambda 0.01 mean, 40-90 ms transport, full push) for ITERS iterations on the +20 mm legs, the
# +10 mm legs and -- the control, same budget -- the original legs.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/leg_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ITERS=${ITERS:-700}
SRC=$(basename $(ls -d logs/rsl_rl/plen_t4_teacher/*_t4_teacher_lcp_lat | tail -1))
for V in Leg20 Leg10 Ctl; do
  TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Lat-$V-v0; [ $V = Ctl ] && TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Lat-v0
  RUN=t4_leg_$V
  log "START $RUN task $TASK from $SRC/model_18249 for $ITERS iterations"
  timeout -s INT -k 120 7000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs 4096 --max_iterations $ITERS --seed 1 --run_name $RUN --resume --load_run $SRC \
      --checkpoint model_18249.pt env.push_curriculum_start=1.0 agent.algorithm.lcp_coef=0.01 \
      agent.algorithm.lcp_mode=mean > logs/t4/teacher_$RUN.log 2>&1
  rc=$?
  pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
  R=$(ls -d logs/rsl_rl/plen_t4_teacher/*_$RUN 2>/dev/null | tail -1)
  CK=$(ls $R/model_*.pt 2>/dev/null | sort -V | tail -1)
  log "END $RUN rc=$rc last=$CK $(grep -a 'Mean episode length' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
done
log "CHAIN DONE"
