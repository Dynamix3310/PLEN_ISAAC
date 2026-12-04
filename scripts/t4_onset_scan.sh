#!/bin/bash
# 2026-11-24: when does a FROM-SCRATCH Track 4 teacher start to walk? Walk+shove eval of the
# Slow32 run (resume false, original legs) at several iterations, to size the longer-leg retrains.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/onset_scan.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
R=$PWD/logs/rsl_rl/plen_t4_teacher/2026-11-22_03-48-21_t4_teacher_slow32
mkdir -p logs/t4/legs
for IT in 250 500 1000 1500 2000 3000 4000 5000 6000 6800; do
  tag=onset_slow32_$IT
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task PLEN-Track4-Walk-Slow32-v0 \
      --checkpoint $R/model_$IT.pt --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-600)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
done
log "ONSET SCAN DONE"
