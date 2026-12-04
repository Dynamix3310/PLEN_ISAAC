#!/bin/bash
# Track 4 slow32 teacher NOW (operator, 2026-11-22 03:45: drop stage 3, start slow32, 10000 iterations).
# smoke test (abort on failure) -> teacher from scratch, 10000 iterations -> GUI on the last checkpoint.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/slow32_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC

log "NOW: smoke test PLEN-Track4-Walk-Slow32-Distill-v0"
SMOKE_TASK=PLEN-Track4-Walk-Slow32-Distill-v0 timeout -k 10 900 python -u scripts/t4_slow_smoke.py --headless \
    --device cuda > logs/t4/slow32_smoke.log 2>&1
grep "^\[SLOW\]" logs/t4/slow32_smoke.log >> $CL
if ! grep -q "\[SLOW SMOKE\] PASS" logs/t4/slow32_smoke.log; then
    log "SMOKE FAILED -- teacher NOT started"; exit 1
fi
pkill -f "^python -u scripts/t4_slow_smoke.py" 2>/dev/null; sleep 10

log "teacher slow32 from scratch, 10000 iterations"
TASK=PLEN-Track4-Walk-Slow32-v0 RUN=t4_teacher_slow32 LOG=logs/t4/teacher_slow32.log I1=10000 \
    bash scripts/t4_teacher.sh
rc=$?
log "teacher ended rc=$rc"
grep -q Traceback logs/t4/teacher_slow32.log && { log "TRACEBACK in teacher log"; exit 1; }
sleep 15

T=$(ls -d logs/rsl_rl/plen_t4_teacher/*_t4_teacher_slow32 | tail -1)
CK=$(ls $T/model_*.pt | sort -V | tail -1)
log "GUI on $CK"
DISPLAY=:0 XAUTHORITY=${XAUTH:-} WAYLAND_DISPLAY=wayland-0 nohup python -u scripts/rsl_rl/play.py \
    --task PLEN-Track4-Walk-Slow32-v0 --device cuda --num_envs 16 --checkpoint $PWD/$CK \
    env.push_curriculum_start=1.0 > logs/t4/play_slow32_gui.log 2>&1 &
log "CHAIN DONE"
