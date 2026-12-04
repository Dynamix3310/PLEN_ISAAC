#!/bin/bash
# 2026-11-29 operator: after F, (1) a stand-only candidate pushed hard enough that it must take a
# catch step (F2), (2) MuJoCo search for other parameter sets that reproduce the real 6 Hz shake
# (CPU, separate), (3) more candidates if the found sets break the current ones, else keep training A.
# GPU work is a QUEUE so it can be changed while running: logs/t4/sunday_queue.txt, one job per line,
#   cand K TASK ECFG SRC SIT N SEED LR KIND PUSH0 [hydra...]   SRC=@K -> run t4_ws_K, SIT=- -> its latest,
#                                                              PUSH0=- -> keep the cfg's own push ramp
#   probe TAG TASK SRC                                         push probe (scripts/t4_push_probe.py)
# Lines are popped from the top when they start; finished lines go to logs/t4/sunday_done.txt.
# Stop: systemctl --user stop t4-sunday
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


cand() {
  local K=$1 TASK=$2 ECFG=$3 SRC=$4 SIT=$5 N=$6 SEED=$7 LR=$8 KIND=$9; shift 9
  local RUN=t4_ws_$K L=logs/t4/teacher_t4_ws_$K.log
  ( sleep 180; R0=$(ls -td $T/*_$RUN 2>/dev/null | head -1); [ -n "$R0" ] && ln -sfn $PWD/$R0 logs/t4/tb_recent/ ) &   # TensorBoard reads only this dir (whole tree = 3.8 GB RAM -> OOM 12-05)
  log "START $K task=$TASK from $SRC/model_$SIT N=$N lr=$LR $*"
  timeout -s INT -k 120 50000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
      --num_envs ${NENV:-4096} --seed $SEED --run_name $RUN --max_iterations $N --resume --load_run $SRC --checkpoint model_$SIT.pt \
      ${PUSH0:+env.push_curriculum_start=$PUSH0} agent.algorithm.lcp_mode=mean agent.algorithm.actor_freeze_updates=0 \
      agent.algorithm.lr_init=$LR "$@" > $L 2>&1
  local rc=$?
  for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 10
  local R=$(ls -td $T/*_$RUN 2>/dev/null | head -1)
  if [ -z "$R" ] || ! ls $R/model_*.pt >/dev/null 2>&1; then log "FAIL $K rc=$rc no checkpoint: $(grep -a -m1 -A3 Traceback $L | tail -1)"; return; fi
  local C=$(latest $R)
  log "TRAINED $K rc=$rc $C ep_len $(grep -a 'Mean episode length' $L | tail -1 | awk '{print $NF}')"
  post $K $TASK $ECFG $C $KIND
}

post() {
  local K=$1 TASK=$2 ECFG=$3 C=$4 KIND=$5 NI; NI=$(basename $C .pt | cut -d_ -f2); local tag=ws_${K}_$NI
  timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/latsweep/sweep_$tag.log 2>&1
  pkill -f "^python -u scripts/t4_lat_sweep.py"; sleep 5
  timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag \
      --hifi "transport_delay_range_ms=(20.0,60.0)" --set lat_curriculum_iters=0 > logs/t4/legs/eval_$tag.log 2>&1
  pkill -f "^python -u scripts/t4_leg_eval.py"; sleep 5
  log "EVAL $K $(grep -a '^\[LEGEVAL\]' logs/t4/legs/eval_$tag.log | head -2 | cut -c1-300)"
  local B=plen_t4_noarm_ws_${K}_$NI
  local GAITP; case $K in T|V*|Z*) GAITP=4.5;; Y*) GAITP=5.5;; U|W*) GAITP=3.2;; esac
  if [ $KIND = nar ]; then   # single-frame: the normal GPU export (needs the GPU, so before the next training)
    T3=$TASK timeout -k 10 1800 bash scripts/t4_make_bundle.sh $C $B > logs/t4/bundles/$B.out 2>&1
    pkill -f "^python -u scripts/rsl_rl/play.py|^python -u scripts/track2_export_deploy.py" 2>/dev/null; sleep 5
    [ -f deploy/$B/pi5_run.py ] && { touch deploy/$B/NOPOT deploy/$B/FOOT_AUTOFAKE; rm -f deploy/$B/ARMS_ON
      echo "NO ARMS_ON (arms+head removed). NOPOT + FOOT_AUTOFAKE." >> deploy/$B/SOURCE.txt; }
  else
    python -u scripts/t4_hist_bundle_cpu.py --ckpt $C --ref-bundle deploy/plen_t4_noarm_nar_7849 --name $B --task $TASK \
        --env-cfg $ECFG --delay-ms 20 60 ${GAITP:+--gait-period $GAITP} > logs/t4/bundles/$B.out 2>&1
  fi
  log "BUNDLE $K $(tail -1 logs/t4/bundles/$B.out)"
  ( TR=/mnt/windows-d/track4_logs/mujoco/trace_$tag; mkdir -p $TR
    for spec in "0.12 0.14 70" "0.16 0.08 40" "0.20 0.10 40" "0.20 0.12 25" "0.18 0.10 30"; do read st pb dl <<< "$spec"
      SIM2SIM_TRACE=$TR/s${st}_p${pb}.npz timeout 1500 nice -n 10 $MJ scripts/mujoco/sim2sim.py --bundle deploy/$B --seeds 2 --walk-s 10 --quiet \
         --delays $dl --stall $st --pband $pb --out $TR/s${st}_p${pb}_sum.json >> logs/t4/mj_$tag.log 2>&1 &
    done; wait
    $MJ scripts/mujoco/osc_cells.py $TR >> logs/t4/mj_$tag.log 2>&1
    # 2026-12-05: board-ready copy (S's runner + START_PHASE 0.15 + YAW_CLAMP 0.25) and the loaded-servo
    # knife (omega0 1.5 rad/s, 18 s walk) -- the only sim test whose ranking matched the robot.
    S0=deploy/plen_t4_noarm_ws_S_15244_ph015_yaw25; BY=deploy/${B}_ph015_yaw25
    if [ -f deploy/$B/policy_fp32.onnx ]; then rm -rf $BY; cp -r deploy/$B $BY; rm -rf $BY/__pycache__
      cp $S0/pi5_run.py $S0/START_PHASE $S0/YAW_CLAMP $BY/
      (cd $BY && python -u pi5_run.py --parity 2>&1 | grep -a "PARITY\] PASS\|FAIL" | tail -1) >> logs/t4/mj_$tag.log
      KNIFE_WALK_S=18 KNIFE_STALL=0.20 KNIFE_OMEGA0=1.5 nice -n 10 $MJ scripts/mujoco/knife_grid.py $BY --mc 48 --jobs 8 \
          --out /mnt/windows-d/track4_logs/mujoco/knife_loaded/s0.20_w1.5_walk18/$(basename $BY) >> logs/t4/mj_$tag.log 2>&1
      log "KNIFE15 $K $(grep -a 'MC 48' logs/t4/mj_$tag.log | tail -1)"
    fi
    log "MUJOCO $K done -> logs/t4/mj_$tag.log" ) &
}


Q=logs/t4/sunday_queue.txt; mkdir -p logs/t4/push
for i in $(seq 4000); do systemctl --user is-active --quiet t4-weekend || break; sleep 30; done
sleep 60
resolve_run() { case $1 in @*) basename $(ls -td $T/*_t4_ws_${1#@} | head -1) ;; *) echo $1 ;; esac; }
while true; do
  line=$(grep -v '^\s*#' $Q | grep -v '^\s*$' | head -1)
  [ -z "$line" ] && break
  n=$(grep -n -F -x -- "$line" $Q | head -1 | cut -d: -f1); sed -i "${n}d" $Q
  set -- $line; kind=$1; shift
  if [ $kind = cand ]; then
    K=$1 TASK=$2 ECFG=$3 SRC=$(resolve_run $4) SIT=$5 N=$6 SEED=$7 LR=$8 KND=$9 P0=${10}; shift 10
    [ "$SIT" = - ] && SIT=$(basename $(latest $T/$SRC) .pt | cut -d_ -f2)
    [ "$P0" = - ] && P0=
    PUSH0=$P0 cand $K $TASK $ECFG $SRC $SIT $N $SEED $LR $KND "$@"
  elif [ $kind = probe ]; then
    TAG=$1 TASK=$2 R=$(resolve_run $3); C=$(latest $T/$R)
    timeout -k 10 1800 python -u scripts/t4_push_probe.py --headless --task $TASK --checkpoint $C --tag $TAG > logs/t4/push/probe_$TAG.log 2>&1
    pkill -f "^python -u scripts/t4_push_probe.py"; sleep 5
    log "PROBE $TAG $C"; grep -a "^\[PUSH\]" logs/t4/push/probe_$TAG.log >> $G || log "PROBE $TAG FAILED $(grep -a -A3 Traceback logs/t4/push/probe_$TAG.log | tail -1)"
  fi
  echo "$(date '+%m-%d %H:%M') $line" >> logs/t4/sunday_done.txt
done
wait
log "SUNDAY QUEUE EMPTY"
