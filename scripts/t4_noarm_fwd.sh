#!/bin/bash
# NoArm weak+lat with forward_progress x4 (operator 2026-11-26 "加強"), resumed from the newest
# nal/nalc checkpoint, until 15:00. Auto-resume after OOM kills; then eval + hiproll on last.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/noarm_rebuild.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-Fwd-v0
DEAD=$(date -d "today 15:00" +%s)
newest() { { echo "5550 2026-11-26_05-38-10_t4_nal_a11"
  for r in $T/*_t4_nal[cf]_a*; do for m in $r/model_*.pt; do [ -f "$m" ] && echo "$(basename $m .pt | cut -d_ -f2) $(basename $r)"; done; done; } | sort -n | tail -1; }
log "FWD (forward_progress x4) from newest nal/nalc checkpoint until 15:00"
for att in 1 2 3 4 5 6 7 8; do
  LEFT=$((DEAD - $(date +%s))); [ $LEFT -lt 300 ] && break
  read IT SRC <<< "$(newest)"; RUN=t4_nalf_a$att
  log "ATTEMPT nalf $att from $SRC@$IT for ${LEFT}s"
  timeout -s INT -k 120 $LEFT python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs 4096 --seed $((80 + att)) --run_name $RUN --max_iterations 20000 --resume --load_run $SRC --checkpoint model_$IT.pt \
      env.push_curriculum_start=1.0 agent.algorithm.lcp_coef=0.01 agent.algorithm.lcp_mode=mean > logs/t4/teacher_$RUN.log 2>&1
  rc=$?
  for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 15
  log "ATTEMPT nalf $att rc=$rc $(grep -a 'Learning iteration' logs/t4/teacher_$RUN.log | tail -1 | tr -s ' ')"
done
read IT SRC <<< "$(newest)"; C=$T/$SRC/model_$IT.pt; tag=nalf_$IT
log "CONT END last=$C"
timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/eval_$tag.log 2>&1
log "EVAL $tag rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | cut -c1-400)"
pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
timeout -k 10 900 python -u scripts/t4_hiproll_probe.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/legs/hiproll_$tag.log 2>&1
log "HIPROLL $tag rc=$? $(grep -a '^\[HIPROLL\]' logs/t4/legs/hiproll_$tag.log | cut -c1-300)"
pkill -f "^python -u scripts/t4_hiproll_probe.py" 2>/dev/null
log "NOARM CONT DONE"
