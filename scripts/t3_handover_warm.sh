#!/bin/bash
# Wait for set A of t3-seeds to finish (bundle + archive), stop that chain before set B gets far,
# discard B's from-scratch partial run, then start the warm-start chain t3-warm.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
until grep -q "SET A DONE" logs/t3_chain/seeds.log || ! systemctl --user is-active -q t3-seeds; do sleep 15; done
systemctl --user stop t3-seeds; sleep 5
echo "[$(date +%F' '%T)] STOPPED after set A: B/C switch to warm start (scripts/t3_sym_warm.sh)" >> logs/t3_chain/seeds.log
mkdir -p logs/t3_chain/stopped_scratch_B
for d in logs/rsl_rl/plen_teacher/*_sym_B_smooth; do [ -d "$d" ] && mv "$d" logs/t3_chain/stopped_scratch_B/; done
systemd-run --user --unit=t3-warm --collect /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2/scripts/t3_sym_warm.sh
