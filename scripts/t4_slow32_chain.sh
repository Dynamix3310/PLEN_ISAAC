#!/bin/bash
# Track 4 slow32 hand-over (operator, 2026-11-22):
#   1. let stage 3 (t4-ft-slow-p70-c) run until 07:00 today, then stop it right after its next
#      checkpoint (saved every 50 iterations, so nothing is lost);
#   2. smoke-test the new PLEN-Track4-Walk-Slow32 task (period x1.6) -- abort if it fails;
#   3. train the slow32 teacher FROM SCRATCH for 8 hours (operator: "先練約8小時，看成果如何");
#   4. open the GUI on the newest teacher checkpoint.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/slow32_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }

UNIT=t4-ft-slow-p70-c
D=logs/rsl_rl/plen_t4_student_ft/2026-11-22_03-08-07_t4_ft_slow_p70_c
T7=$(date -d "2026-11-22 07:00:00 +0800" +%s)
log "waiting for 07:00 (stage 3 unit $UNIT)"
while (( $(date +%s) < T7 )); do
    systemctl --user is-active -q $UNIT || { log "stage 3 already inactive before 07:00"; break; }
    sleep 30
done
if systemctl --user is-active -q $UNIT; then
    last=$(ls $D | grep -oE "model_[0-9]+" | sed s/model_// | sort -n | tail -1)
    log "07:00 reached, last checkpoint model_$last; waiting for the next one"
    t0=$(date +%s)
    while systemctl --user is-active -q $UNIT && (( $(date +%s) - t0 < 1800 )); do
        now=$(ls $D | grep -oE "model_[0-9]+" | sed s/model_// | sort -n | tail -1)
        [ "$now" != "$last" ] && { sleep 5; break; }
        sleep 5
    done
    systemctl --user stop $UNIT
    log "stage 3 stopped; newest checkpoint $(ls $D | grep -oE 'model_[0-9]+' | sort -t_ -k2 -n | tail -1)"
fi
sleep 10

source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
log "smoke test PLEN-Track4-Walk-Slow32-Distill-v0"
SMOKE_TASK=PLEN-Track4-Walk-Slow32-Distill-v0 timeout -k 10 900 python -u scripts/t4_slow_smoke.py --headless \
    --device cuda > logs/t4/slow32_smoke.log 2>&1
grep "^\[SLOW\]" logs/t4/slow32_smoke.log >> $CL
if ! grep -q "\[SLOW SMOKE\] PASS" logs/t4/slow32_smoke.log; then
    log "SMOKE FAILED -- teacher NOT started"; exit 1
fi
pkill -f "^python -u scripts/t4_slow_smoke.py" 2>/dev/null; sleep 10

log "teacher slow32 from scratch, 8 h"
TASK=PLEN-Track4-Walk-Slow32-v0 RUN=t4_teacher_slow32 LOG=logs/t4/teacher_slow32.log I1=20000 \
    timeout --signal=TERM --kill-after=30s 8h bash scripts/t4_teacher.sh
rc=$?
log "teacher ended rc=$rc (124 = the 8 h limit)"
grep -q Traceback logs/t4/teacher_slow32.log && { log "TRACEBACK in teacher log"; exit 1; }
sleep 15

T=$(ls -d logs/rsl_rl/plen_t4_teacher/*_t4_teacher_slow32 | tail -1)
CK=$(ls $T/model_*.pt | sort -V | tail -1)
log "GUI on $CK"
DISPLAY=:0 XAUTHORITY=${XAUTH:-} WAYLAND_DISPLAY=wayland-0 nohup python -u scripts/rsl_rl/play.py \
    --task PLEN-Track4-Walk-Slow32-v0 --device cuda --num_envs 16 --checkpoint $PWD/$CK \
    env.push_curriculum_start=1.0 > logs/t4/play_slow32_gui.log 2>&1 &
log "CHAIN DONE"
