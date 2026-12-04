#!/bin/bash
# Track 4 slow32 WEAK fine-tune (operator, 2026-11-22: "好做完直接接訓練").
# smoke -> resume slow32b model_8500 on PLEN-Track4-Walk-Slow32Weak-v0 for 3000 iterations -> GUI.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/weak_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
log "smoke PLEN-Track4-Walk-Slow32Weak-Distill-v0"
SMOKE_TASK=PLEN-Track4-Walk-Slow32Weak-Distill-v0 timeout -k 10 900 python -u scripts/t4_slow_smoke.py --headless \
    --device cuda > logs/t4/weak_smoke.log 2>&1
grep "^\[SLOW\]" logs/t4/weak_smoke.log >> $CL
if ! grep -q "\[SLOW SMOKE\] PASS" logs/t4/weak_smoke.log; then log "SMOKE FAILED -- not training"; exit 1; fi
pkill -f "^python -u scripts/t4_slow_smoke.py" 2>/dev/null; sleep 10
log "weak fine-tune from slow32b model_8500, +3000 iterations"
TASK=PLEN-Track4-Walk-Slow32Weak-v0 RUN=t4_teacher_slow32weak LOG=logs/t4/teacher_slow32weak.log I1=3000 \
  EXTRA_ARGS="--resume --load_run 2026-11-22_16-17-46_t4_teacher_slow32b --checkpoint model_8500.pt" \
  bash scripts/t4_teacher.sh
rc=$?
log "fine-tune ended rc=$rc"
grep -q Traceback logs/t4/teacher_slow32weak.log && { log "TRACEBACK"; exit 1; }
sleep 15
T=$(ls -d logs/rsl_rl/plen_t4_teacher/*_t4_teacher_slow32weak | tail -1)
CK=$(ls $T/model_*.pt | sort -V | tail -1)
log "GUI on $CK"
DISPLAY=:0 XAUTHORITY=${XAUTH:-} nohup python -u scripts/rsl_rl/play.py \
    --task PLEN-Track4-Walk-Slow32Weak-v0 --device cuda --num_envs 16 --checkpoint $PWD/$CK \
    env.push_curriculum_start=1.0 > logs/t4/play_slow32weak_gui.log 2>&1 &
log "CHAIN DONE"
