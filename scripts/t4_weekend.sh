#!/bin/bash
# 2026-11-28 operator: robot unavailable until Sunday night -> train several DIFFERENT RealServo candidates
# back to back so all can be tried on the robot. Waits for candidate A (t4_realservo.sh) to free the GPU.
#   B smooth   : RealServo, action_rate -0.25, lcp 0.03          from A final, 1000 it
#   C wide     : stall 0.12-0.19 Nm, band 0.06-0.16, 15-80 ms     from A final, 1500 it
#   D feetoff  : RealServo + original heavy foot-IMU faults       from h24 9048, 1500 it
#   E nar      : single-frame actor on RealServo                  from nar 7849, 2000 it
#   F stand    : RealServo, stand_env_frac 1.0 (stand only)        from A final,  800 it
# Each: train -> Isaac latency sweep + leg eval (20-60 ms) -> bundle -> MuJoCo closed-loop shake cells
# (CPU, in the background, so the next training starts at once).
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; MJ=/home/dynamix/venvs/mj/bin/python; G=logs/t4/weekend.log
log() { echo "$(date '+%m-%d %H:%M') $*" >> $G; }
mkdir -p logs/t4/latsweep logs/t4/legs logs/t4/bundles
H24RUN=2026-11-27_12-33-59_t4_hist_h24_a1; NARRUN=2026-11-26_16-07-47_t4_nar_a1
HIST=PLEN-Track4-Walk-RealServo-LCP-Hist-NoArm-v0
latest() { ls $1/model_*.pt | sort -V | tail -1; }   # sort -t_ on the full path broke at 10000 (picked 9950 over 11047)

ARUN=$(basename $(ls -td $T/*_t4_realservo_a1 | head -1)); AIT=$(basename $(latest $T/$ARUN) .pt | cut -d_ -f2)
log "A trained: $ARUN model_$AIT (A chain's own post-processing evaluated 9950 by the sort bug -> redone here)"

# cand <key> <task> <envcfg-class> <src_run> <src_it> <N> <seed> <lr> <hist|nar> [extra hydra overrides...]
cand() {
  local K=$1 TASK=$2 ECFG=$3 SRC=$4 SIT=$5 N=$6 SEED=$7 LR=$8 KIND=$9; shift 9
  local RUN=t4_ws_$K L=logs/t4/teacher_t4_ws_$K.log
  log "START $K task=$TASK from $SRC/model_$SIT N=$N lr=$LR $*"
  timeout -s INT -k 120 50000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs 4096 --seed $SEED --run_name $RUN --max_iterations $N --resume --load_run $SRC --checkpoint model_$SIT.pt \
      env.push_curriculum_start=1.0 agent.algorithm.lcp_mode=mean agent.algorithm.actor_freeze_updates=0 \
      agent.algorithm.lr_init=$LR "$@" > $L 2>&1
  local rc=$?
  for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 10
  local R=$(ls -td $T/*_$RUN 2>/dev/null | head -1)
  if [ -z "$R" ] || ! ls $R/model_*.pt >/dev/null 2>&1; then log "FAIL $K rc=$rc no checkpoint: $(grep -a -m1 -A3 Traceback $L | tail -1)"; return; fi
  local C=$(latest $R)
  log "TRAINED $K rc=$rc $C ep_len $(grep -a 'Mean episode length' $L | tail -1 | awk '{print $NF}')"
  post $K $TASK $ECFG $C $KIND
}

# post <key> <task> <envcfg-class> <checkpoint> <hist|nar>: evals (GPU), bundle, MuJoCo cells (CPU, background)
post() {
  local K=$1 TASK=$2 ECFG=$3 C=$4 KIND=$5 NI; NI=$(basename $C .pt | cut -d_ -f2); local tag=ws_${K}_$NI
  timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/latsweep/sweep_$tag.log 2>&1
  pkill -f "^python -u scripts/t4_lat_sweep.py"; sleep 5
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag \
      --hifi "transport_delay_range_ms=(20.0,60.0)" --set lat_curriculum_iters=0 > logs/t4/legs/eval_$tag.log 2>&1
  pkill -f "^python -u scripts/t4_leg_eval.py"; sleep 5
  log "EVAL $K $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | head -2 | cut -c1-300)"
  local B=plen_t4_noarm_ws_${K}_$NI
  if [ $KIND = nar ]; then   # single-frame: the normal GPU export (needs the GPU, so before the next training)
    T3=$TASK timeout -k 10 1800 bash scripts/t4_make_bundle.sh $C $B > logs/t4/bundles/$B.out 2>&1
    pkill -f "^python -u scripts/rsl_rl/play.py|^python -u scripts/track2_export_deploy.py" 2>/dev/null; sleep 5
    [ -f deploy/$B/pi5_run.py ] && { touch deploy/$B/NOPOT deploy/$B/FOOT_AUTOFAKE; rm -f deploy/$B/ARMS_ON
      echo "NO ARMS_ON (arms+head removed). NOPOT + FOOT_AUTOFAKE." >> deploy/$B/SOURCE.txt; }
  else
    python -u scripts/t4_hist_bundle_cpu.py --ckpt $C --ref-bundle deploy/plen_t4_noarm_nar_7849 --name $B --task $TASK \
        --env-cfg $ECFG --delay-ms 20 60 > logs/t4/bundles/$B.out 2>&1
  fi
  log "BUNDLE $K $(tail -1 logs/t4/bundles/$B.out)"
  ( TR=/mnt/windows-d/track4_logs/mujoco/trace_$tag; mkdir -p $TR
    for spec in "0.12 0.14 70" "0.16 0.08 40" "0.20 0.10 40" "0.20 0.12 25" "0.18 0.10 30"; do read st pb dl <<< "$spec"
      SIM2SIM_TRACE=$TR/s${st}_p${pb}.npz timeout 1500 nice -n 10 $MJ scripts/mujoco/sim2sim.py --bundle deploy/$B --seeds 2 --walk-s 10 --quiet \
         --delays $dl --stall $st --pband $pb --out $TR/s${st}_p${pb}_sum.json >> logs/t4/mj_$tag.log 2>&1 &
    done; wait
    $MJ scripts/mujoco/osc_cells.py $TR >> logs/t4/mj_$tag.log 2>&1
    log "MUJOCO $K done -> logs/t4/mj_$tag.log" ) &
}

post A $HIST PlenTrack4WalkRealServoHistNoArmEnvCfg $T/$ARUN/model_$AIT.pt hist
cand B PLEN-Track4-Walk-RealServoSmooth-LCP-Hist-NoArm-v0 PlenTrack4WalkRealServoSmoothHistNoArmEnvCfg   $ARUN   $AIT 1000 131 5e-5 hist agent.algorithm.lcp_coef=0.03
cand C PLEN-Track4-Walk-RealServoWide-LCP-Hist-NoArm-v0 PlenTrack4WalkRealServoWideHistNoArmEnvCfg     $ARUN   $AIT 1500 132 5e-5 hist agent.algorithm.lcp_coef=0.01
cand D PLEN-Track4-Walk-RealServoFeetOff-LCP-Hist-NoArm-v0 PlenTrack4WalkRealServoFeetOffHistNoArmEnvCfg  $H24RUN 9048 1500 133 1e-4 hist agent.algorithm.lcp_coef=0.01
cand E PLEN-Track4-Walk-RealServo-LCP-Nar-NoArm-v0 PlenTrack4WalkRealServoNarNoArmEnvCfg          $NARRUN 7849 2000 134 1e-4 nar  agent.algorithm.lcp_coef=0.01
cand F $HIST              PlenTrack4WalkRealServoHistNoArmEnvCfg         $ARUN   $AIT  800 135 5e-5 hist agent.algorithm.lcp_coef=0.01 env.stand_env_frac=1.0
wait
log "WEEKEND DONE"
