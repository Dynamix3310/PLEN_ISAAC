#!/bin/bash
# 2026-11-25 operator: NoArm (no arms/head, 621 g) + stronger foot lift (sole-corner clearance, 20 mm,
# lift x12, scuff -3/s), fine-tuned from lcp_lat model_18249 (weak servo + 40-90 ms, steps 17 % single
# support). LCP runner kept (18249's lineage). Push: 0.5 -> full over 500 iterations (body changed).
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-Lift-v0; RUN=t4_noarm_lift_ftr
SRC=2026-11-25_15-33-35_t4_noarm_lift_ft
log "START $RUN task $TASK from $SRC/model_18249 for 1949 iterations (push 0.55 -> 1 over 450, OOM resume)"
timeout -s INT -k 120 20000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
    --num_envs 4096 --max_iterations 1949 --seed 1 --run_name $RUN --resume --load_run $SRC --checkpoint model_18300.pt \
    env.push_curriculum_start=0.55 env.push_curriculum_iters=450 > logs/t4/teacher_$RUN.log 2>&1
rc=$?
pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 15
R=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_$RUN | tail -1)
CK=$(ls $R/model_*.pt 2>/dev/null | sort -V | tail -1)
log "END $RUN rc=$rc last=$CK $(grep -a 'Mean episode length' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
for C in $R/model_19250.pt $CK; do
  [ -f "$C" ] || { log "EVAL $C: no checkpoint"; continue; }
  IT=$(basename $C .pt | cut -d_ -f2); tag=noarm_lift_$IT
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
  timeout -k 10 900 python -u scripts/t4_hiproll_probe.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/hiproll_$tag.log 2>&1
  log "HIPROLL $tag rc=$? $(grep -a '^\[HIPROLL\]' logs/t4/legs/hiproll_$tag.log | cut -c1-300)"
  pkill -f "^python -u scripts/t4_hiproll_probe.py" 2>/dev/null; sleep 5
done
log "NOARM LIFT FT DONE"
