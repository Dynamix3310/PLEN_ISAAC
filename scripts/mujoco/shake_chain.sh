#!/bin/bash
# 2026-11-29: after F, search MuJoCo for parameter sets where h24 9048 shakes like the robot, then
# run every weekend candidate through the shaking cells. Log: logs/t4/shake_search.log
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4; cd $W || exit 1
G=logs/t4/shake_search.log; log() { echo "$(date '+%m-%d %H:%M') $*" >> $G; }
S=/mnt/windows-d/track4_logs/mujoco/shake; REF=deploy/plen_t4_noarm_h24_9048
for i in $(seq 1000); do grep -q "MUJOCO F done" logs/t4/weekend.log && break; sleep 20; done
log "start grid on $REF"
bash scripts/mujoco/shake_search.sh grid $REF $S/ref_grid >> $G 2>&1
bash scripts/mujoco/shake_search.sh other $REF $S/ref_other >> $G 2>&1
cat $S/ref_grid/cells.txt $S/ref_other/cells.txt > $S/ref_all.txt
python3 scripts/mujoco/shake_match.py pick $S/ref_all.txt $S/shake_cells.txt --max 60 >> $G 2>&1
log "picked $(wc -l < $S/shake_cells.txt) shaking cells; running candidates"
for B in $(ls -d deploy/plen_t4_noarm_ws_*_* | sort) $REF; do
  n=$(basename $B); [ -d $S/cand_$n ] && continue
  bash scripts/mujoco/shake_search.sh cells $B $S/cand_$n $S/shake_cells.txt >> $G 2>&1
done
python3 scripts/mujoco/shake_match.py score $S/cand_*/cells.txt >> $G 2>&1
log "SHAKE SEARCH DONE"
