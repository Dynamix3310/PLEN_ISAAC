#!/bin/bash
# Track 4 slow32 teacher RESUME (operator, 2026-11-22 15:xx: "繼續訓練").
# The first run was OOM-killed at 14:40 at iteration 6837; resume model_6800 for 3200 more (-> 10000).
# Push curriculum was already full at 6055, so pin it at 1.0 (the counter restarts on resume).
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/slow32_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
log "RESUME slow32 teacher from model_6800, +3200 iterations"
TASK=PLEN-Track4-Walk-Slow32-v0 RUN=t4_teacher_slow32b LOG=logs/t4/teacher_slow32b.log I1=3200 \
  EXTRA_ARGS="--resume --load_run 2026-11-22_03-48-21_t4_teacher_slow32 --checkpoint model_6800.pt env.push_curriculum_start=1.0" \
  bash scripts/t4_teacher.sh
rc=$?
log "resume ended rc=$rc"
grep -q Traceback logs/t4/teacher_slow32b.log && { log "TRACEBACK in resume log"; exit 1; }
sleep 15
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
T=$(ls -d logs/rsl_rl/plen_t4_teacher/*_t4_teacher_slow32b | tail -1)
CK=$(ls $T/model_*.pt | sort -V | tail -1)
log "GUI on $CK"
DISPLAY=:0 XAUTHORITY=${XAUTH:-} nohup python -u scripts/rsl_rl/play.py \
    --task PLEN-Track4-Walk-Slow32-v0 --device cuda --num_envs 16 --checkpoint $PWD/$CK \
    env.push_curriculum_start=1.0 > logs/t4/play_slow32b_gui.log 2>&1 &
log "CHAIN DONE"
