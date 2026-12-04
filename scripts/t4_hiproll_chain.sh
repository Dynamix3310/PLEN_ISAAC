#!/bin/bash
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4 || exit 1
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
T=logs/rsl_rl/plen_t4_teacher
run() { timeout -k 10 900 python -u scripts/t4_hiproll_probe.py --headless --task $1 --checkpoint $2 --tag $3 > logs/t4/legs/hiproll_$3.log 2>&1
  echo "$(date '+%F %T') HIPROLL $3 rc=$? $(grep -a '^\[HIPROLL\]' logs/t4/legs/hiproll_$3.log | cut -c1-400)" >> logs/t4/scratch_chain.log
  pkill -f "^python -u scripts/t4_hiproll_probe.py" 2>/dev/null; sleep 5; }
run PLEN-Track4-Walk-Slow32-v0 $T/2026-11-22_03-48-21_t4_teacher_slow32/model_6800.pt strong_slow32_6800
run PLEN-Track4-Walk-Slow32Weak-LCP-Lat-v0 $T/2026-11-23_18-02-46_t4_teacher_lcp_lat/model_18249.pt weaklat_lcp_18249
run PLEN-Track4-Walk-Slow32Weak-Lat-v0 $T/2026-11-25_14-22-43_t4_scratch_Ctlr/model_1850.pt weaklat_scratchCtl_1850
