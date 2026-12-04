#!/bin/bash
# 2026-11-25 operator: train a robot without arms and head, same legs, from scratch (same recipe as Ctl).
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/scratch_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
while systemctl --user is-active -q t4-hiproll; do sleep 20; done
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
U=source/PLEN_ISSAC/usd_real/plen_m_noarm
timeout -k 10 900 python -u scripts/tools/convert_urdf.py $PWD/source/PLEN_ISSAC/real_urdf/plen_real_m_noarm.urdf \
    $PWD/$U/plen_m_noarm.usd --joint-stiffness 2.0 --joint-damping 0.1 --headless > logs/t4/convert_noarm.log 2>&1
pkill -f "scripts/tools/convert_urdf.py" 2>/dev/null; sleep 3
[ -f $U/plen_m_noarm.usd ] || { log "NOARM USD conversion FAILED"; exit 1; }
log "NOARM USD converted"
VARIANTS=NoArm bash scripts/t4_scratch_chain.sh
