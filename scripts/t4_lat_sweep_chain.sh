#!/bin/bash
# P0 fixed-latency sweep over the NoArm lineage (2026-11-27). One checkpoint at a time (one GPU).
cd "$(dirname "$0")/.."
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=PLEN-Track4-Walk-Slow32Weak-LCP-Lat-NoArm-v0
R=logs/rsl_rl/plen_t4_teacher
mkdir -p logs/t4/latsweep
for spec in \
  "nar_7849 $R/2026-11-26_16-07-47_t4_nar_a1/model_7849.pt" \
  "naw_3850 $R/2026-11-26_02-17-21_t4_naw_a11/model_3850.pt" \
  "nal_5550 $R/2026-11-26_05-38-10_t4_nal_a11/model_5550.pt" \
  "nalf_8000 $R/2026-11-26_10-11-55_t4_nalf_a1/model_8000.pt" \
  "nar_5850 $R/2026-11-26_16-07-47_t4_nar_a1/model_5850.pt" ; do
  set -- $spec; tag=$1; C=$2
  echo "$(date '+%F %T') SWEEP $tag start" >> logs/t4/noarm_rebuild.log
  timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $T --checkpoint $C --tag $tag > logs/t4/latsweep/sweep_$tag.log 2>&1
  rc=$?
  echo "$(date '+%F %T') SWEEP $tag rc=$rc $(grep -a 'D90=' logs/t4/latsweep/sweep_$tag.log | tail -1)" >> logs/t4/noarm_rebuild.log
  pkill -f "^python -u scripts/t4_lat_sweep.py" 2>/dev/null; sleep 5
done
echo "$(date '+%F %T') LATSWEEP CHAIN DONE" >> logs/t4/noarm_rebuild.log
