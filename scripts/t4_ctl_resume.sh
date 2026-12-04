#!/bin/bash
# 2026-11-25 13:16 operator paused Ctl scratch at model_1500. Resume 1500 -> 3999, push ramp re-based
# (counter restarts on resume): scale 1500/3000 = 0.5, full after 1500 more iterations, same as Leg10/Leg20.
# Then evals at 1000/1500/3000/last for comparison with scratch_Leg10_* and scratch_Leg20_last.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=PLEN-Track4-Walk-Slow32Weak-Lat-v0
R0=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/2026-11-25_10-38-29_t4_scratch_Ctl)
log "RESUME t4_scratch_Ctlr from $(basename $R0)/model_1500 for 2500 iterations (push 0.5 -> 1 over 1500)"
timeout -s INT -k 120 20000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
    --num_envs 4096 --max_iterations 2500 --seed 1 --run_name t4_scratch_Ctlr --resume \
    --load_run $(basename $R0) --checkpoint model_1500.pt \
    env.push_curriculum_start=0.5 env.push_curriculum_iters=1500 > logs/t4/teacher_t4_scratch_Ctlr.log 2>&1
rc=$?
pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
R=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_t4_scratch_Ctlr | tail -1)
CK=$(ls $R/model_*.pt 2>/dev/null | sort -V | tail -1)
log "END t4_scratch_Ctlr rc=$rc last=$CK $(grep -a 'Mean episode length' logs/t4/teacher_t4_scratch_Ctlr.log | tail -1 | tr -s ' ')"
for C in $R0/model_1000.pt $R0/model_1500.pt $R/model_3000.pt $CK; do
  [ -f "$C" ] || { log "EVAL $C: no checkpoint"; continue; }
  IT=$(basename $C .pt | cut -d_ -f2); tag=scratch_Ctl_$IT
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag \
      > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
done
log "CTL DONE"
