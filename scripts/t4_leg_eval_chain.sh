#!/bin/bash
# After t4_leg_chain.sh: walk + shove evaluation of each variant's last checkpoint (and of the start
# point model_18249 on its own legs) at the trained 40-90 ms and at 60-80 ms transport delay.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/leg_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
L6080='--hifi transport_delay_range_ms=(60.0,80.0) --hifi system_delay_max_steps=95 --set system_delay_max_steps=95'
SRC=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_t4_teacher_lcp_lat | tail -1)/model_18249.pt
ev() {  # tag task ckpt extra...
  local tag=$1 task=$2 ck=$3; shift 3
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $task --checkpoint $ck --tag $tag "$@" \
      > logs/t4/legs/eval_$tag.log 2>&1
  log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-400)"
  pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
}
mkdir -p logs/t4/legs
for V in Ctl Leg10 Leg20; do
  R=$(ls -d $PWD/logs/rsl_rl/plen_t4_teacher/*_t4_leg_$V 2>/dev/null | tail -1)
  CK=$(ls $R/model_*.pt 2>/dev/null | sort -V | tail -1)
  TASK=PLEN-Track4-Walk-Slow32Weak-Lat-$V-v0; [ $V = Ctl ] && TASK=PLEN-Track4-Walk-Slow32Weak-Lat-v0
  [ -n "$CK" ] || { log "EVAL $V: no checkpoint"; continue; }
  ev ${V}_lat4090 $TASK $CK
  ev ${V}_lat6080 $TASK $CK $L6080
done
ev start18249_lat4090 PLEN-Track4-Walk-Slow32Weak-Lat-v0 $SRC
log "EVAL CHAIN DONE"
