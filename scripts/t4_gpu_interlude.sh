#!/bin/bash
# 2026-11-27 operator: "when A (h24) finishes, run the other GPU jobs first, then continue with B".
# Freezes the running t4_hist_ab.sh (SIGSTOP on the bash only) once h24 reaches its last iteration,
# lets the h24 trainer finish and exit on its own, runs the interlude jobs, then SIGCONTs the chain,
# which carries on exactly where it was (h24 bookkeeping -> oracle -> final sweeps/evals).
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/noarm_rebuild.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher
AB=$(systemctl --user show -p MainPID --value t4-hist-ab)
[ -z "$AB" ] || [ "$AB" = 0 ] && { log "INTERLUDE: t4-hist-ab not running, abort"; exit 1; }
H24LOG=logs/t4/teacher_t4_hist_h24_a1.log
log "INTERLUDE armed: waiting for h24 iteration 9048 (chain pid $AB)"
until grep -aq "Learning iteration 9048/9049" $H24LOG; do
  systemctl --user is-active -q t4-hist-ab || { log "INTERLUDE: chain ended before h24 finished, abort"; exit 1; }
  # if h24 crashed and the chain moved on to a retry, just keep waiting on the latest h24 log
  H24LOG=$(ls -t logs/t4/teacher_t4_hist_h24_a*.log | head -1)
  sleep 20
done
kill -STOP $AB; log "INTERLUDE: chain frozen (SIGSTOP $AB); waiting for the h24 trainer to exit"
# Isaac sometimes hangs on clean exit after printing everything ([[isaac-hangs-on-clean-exit]]):
# give it 4 min after the final checkpoint, then kill the anchored trainer.
for i in $(seq 1 48); do
  pgrep -f "^python -u scripts/rsl_rl/train.py" >/dev/null || break
  sleep 5
done
pgrep -f "^python -u scripts/rsl_rl/train.py" >/dev/null && { pkill -9 -f "^python -u scripts/rsl_rl/train.py"; log "INTERLUDE: trainer hung on exit, killed"; sleep 15; }
RUN=$(ls -td $T/*_t4_hist_h24_a* | head -1); H24=$(ls $RUN/model_*.pt | sort -t_ -k2 -n | tail -1)
NAR=$T/2026-11-26_16-07-47_t4_nar_a1/model_7849.pt
log "INTERLUDE start: h24 final $H24"

# 1. Isaac passive drop reference for the MuJoCo sim2sim (no policy, spawn pose), 65 and 20 ms
for D in 65 20; do
  timeout -k 10 600 python -u scripts/mujoco/isaac_passive_ref.py --headless --delay-ms $D > logs/t4/isaac_passive_$D.log 2>&1
  log "INTERLUDE passive $D ms rc=$? $(grep -a '\[PASSIVE\]' logs/t4/isaac_passive_$D.log | grep -E "'t': (0.5|1.0|3.0)," | tr '\n' ' ' | cut -c1-500)"
  pkill -f "^python -u scripts/mujoco/isaac_passive_ref.py" 2>/dev/null; sleep 5
done
# 2. fixed-latency sweeps WITH the new start-fall count: the h24 result (the A/B question, early)
#    and the nar_7849 baseline re-measured under the same protocol
for spec in "PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0|$H24|hist_h24_$(basename $H24 .pt | cut -d_ -f2)" \
            "PLEN-Track4-Walk-Slow32Weak-LCP-LatRamp-NoArm-v0|$NAR|nar_7849_sf"; do
  IFS='|' read TASK CK TAG <<< "$spec"
  timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $TASK --checkpoint $CK --tag $TAG > logs/t4/latsweep/sweep_$TAG.log 2>&1
  log "INTERLUDE SWEEP $TAG rc=$? $(grep -a 'D90=' logs/t4/latsweep/sweep_$TAG.log | tail -1)"
  pkill -f "^python -u scripts/t4_lat_sweep.py" 2>/dev/null; sleep 5
done
# 3. h24 walk/shove eval (with the new actuator-saturation metrics)
TAG=hist_h24_$(basename $H24 .pt | cut -d_ -f2)
timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0 --checkpoint $H24 --tag $TAG \
    --hifi "transport_delay_range_ms=(40.0,90.0)" --set lat_curriculum_iters=0 > logs/t4/legs/eval_$TAG.log 2>&1
log "INTERLUDE EVAL $TAG rc=$? $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$TAG.log | cut -c1-400)"
pkill -f "^python -u scripts/t4_leg_eval.py" 2>/dev/null; sleep 5
# 4. nar_7849 on-robot bundle (local only -- pushing to the board needs the operator), for MuJoCo
T3=PLEN-Track4-Walk-Slow32Weak-LCP-LatRamp-NoArm-v0 timeout -k 10 1800 bash scripts/t4_make_bundle.sh $NAR plen_t4_noarm_nar_7849 > logs/t4/bundles/plen_t4_noarm_nar_7849.out 2>&1
B=deploy/plen_t4_noarm_nar_7849
if [ -f $B/pi5_run.py ]; then touch $B/NOPOT $B/FOOT_AUTOFAKE; rm -f $B/ARMS_ON
  echo "NO ARMS_ON (arms+head removed). NOPOT + FOOT_AUTOFAKE." >> $B/SOURCE.txt; fi
log "INTERLUDE BUNDLE nar_7849 rc=$? $(tail -1 logs/t4/bundles/plen_t4_noarm_nar_7849.out)"
pkill -f "^python -u scripts/rsl_rl/play.py|^python -u scripts/track2_export_deploy.py" 2>/dev/null; sleep 5

kill -CONT $AB; log "INTERLUDE DONE: chain resumed (SIGCONT $AB) -> oracle"
