#!/bin/bash
# 2026-11-25 06:15: root disk filled (unattended kernel upgrade 06:07) and killed the Leg10 scratch
# run at it 1961. Checkpoints live on D: (logs/rsl_rl -> /mnt/windows-d), last model_1950.
# Resume Leg10 1950 -> 3999 with the push ramp re-based (the counter restarts on resume):
# scale at 1950 = 1950/3000 = 0.65, full again after 1050 more iterations -- same schedule as Leg20.
# Then evals, then the Ctl from-scratch run via t4_scratch_chain.sh.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=PLEN-Track4-Walk-Slow32Weak-Lat-Leg10-v0
R0=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_t4_scratch_Leg10 | head -1)
log "RESUME t4_scratch_Leg10r from $(basename $R0)/model_1950 for 2050 iterations (push 0.65 -> 1 over 1050)"
timeout -s INT -k 120 20000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
    --num_envs 4096 --max_iterations 2050 --seed 1 --run_name t4_scratch_Leg10r --resume \
    --load_run $(basename $R0) --checkpoint model_1950.pt \
    env.push_curriculum_start=0.65 env.push_curriculum_iters=1050 > logs/t4/teacher_t4_scratch_Leg10r.log 2>&1
rc=$?
pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
R=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_t4_scratch_Leg10r | tail -1)
CK=$(ls $R/model_*.pt 2>/dev/null | sort -V | tail -1)
log "END t4_scratch_Leg10r rc=$rc last=$CK $(grep -a 'Mean episode length' logs/t4/teacher_t4_scratch_Leg10r.log | tail -1 | tr -s ' ')"
for C in $R0/model_1000.pt $R0/model_1950.pt $R/model_3000.pt $CK; do
  [ -f "$C" ] || { log "EVAL $C: no checkpoint"; continue; }
  IT=$(basename $C .pt | cut -d_ -f2); tag=scratch_Leg10_$IT
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag \
      > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
done
VARIANTS=Ctl bash scripts/t4_scratch_chain.sh
