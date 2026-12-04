#!/bin/bash
# 2026-11-28 operator: fine-tune h24 9048 on the servo/delay FITTED TO THE ROBOT + light foot-IMU faults
# (task -RealServo-LCP-Hist-NoArm, see PlenTrack4WalkRealServoHistNoArmEnvCfg). Then: Isaac latency sweep
# and leg eval, a CPU bundle, and the MuJoCo closed-loop shake check at the fitted servo values.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; TASK=PLEN-Track4-Walk-RealServo-LCP-Hist-NoArm-v0
SRC=2026-11-27_12-33-59_t4_hist_h24_a1; IT=9048; N=${N:-2000}; RUN=t4_realservo_a1; L=logs/t4/teacher_$RUN.log
timeout -s INT -k 120 90000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
    --num_envs 4096 --seed 130 --run_name $RUN --max_iterations $N --resume --load_run $SRC --checkpoint model_$IT.pt \
    env.push_curriculum_start=1.0 agent.algorithm.lcp_coef=0.01 agent.algorithm.lcp_mode=mean \
    agent.algorithm.actor_freeze_updates=0 agent.algorithm.lr_init=1e-4 > $L 2>&1
echo "TRAIN rc=$?" >> $L
for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 10
R=$(ls -td $T/*_$RUN | head -1); C=$(ls $R/model_*.pt | sort -V | tail -1); NI=$(basename $C .pt | cut -d_ -f2); tag=realservo_$NI
timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/latsweep/sweep_$tag.log 2>&1
pkill -f "^python -u scripts/t4_lat_sweep.py"; sleep 5
timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag --hifi "transport_delay_range_ms=(20.0,60.0)" --set lat_curriculum_iters=0 > logs/t4/legs/eval_$tag.log 2>&1
pkill -f "^python -u scripts/t4_leg_eval.py"; echo "EVAL DONE $C" >> $L
B=plen_t4_noarm_realservo_$NI; MJ=/home/dynamix/venvs/mj/bin/python
python -u scripts/t4_hist_bundle_cpu.py --ckpt $C --ref-bundle deploy/plen_t4_noarm_nar_7849 --name $B --task $TASK \
    --env-cfg PlenTrack4WalkRealServoHistNoArmEnvCfg --delay-ms 20 60 > logs/t4/bundles/$B.out 2>&1
echo "BUNDLE rc=$? $(tail -1 logs/t4/bundles/$B.out)" >> $L
TR=/mnt/windows-d/track4_logs/mujoco/trace_$tag; mkdir -p $TR
for spec in "0.12 0.14 70" "0.16 0.08 40" "0.20 0.10 40" "0.20 0.12 25" "0.18 0.10 30"; do read st pb dl <<< "$spec"
  SIM2SIM_TRACE=$TR/s${st}_p${pb}.npz timeout 1500 $MJ scripts/mujoco/sim2sim.py --bundle deploy/$B --seeds 2 --walk-s 10 --quiet \
     --delays $dl --stall $st --pband $pb --out $TR/s${st}_p${pb}_sum.json >> logs/t4/mj_$tag.log 2>&1 &
done; wait
$MJ scripts/mujoco/osc_cells.py $TR >> logs/t4/mj_$tag.log 2>&1
echo "CHAIN DONE $C" >> $L
