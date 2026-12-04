#!/bin/bash
# 2026-11-27 operator: the foot-IMU fault model is too heavy (the h24 policy ignores both foot IMUs
# entirely: open-loop gain 0 at every frequency) and the left foot IMU rarely drops out now.
# Fine-tune h24 model_9048 with a much lighter fault model; everything else unchanged.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=logs/rsl_rl/plen_t4_teacher; TASK=PLEN-Track4-Walk-Slow32Weak-LCP-Hist-NoArm-v0
SRC=2026-11-27_12-33-59_t4_hist_h24_a1; IT=9048; N=${N:-2000}; RUN=t4_h24_fimu_a1
FIMU="env.foot_imu_noise_acc=2.0 env.foot_imu_noise_gyro=1.0 env.foot_imu_clean_frac=0.5 env.foot_imu_freeze_prob=0.0002 env.foot_imu_freeze_rail_frac=0.25"
timeout -s INT -k 120 90000 python -u scripts/rsl_rl/train.py --headless --device cuda --task $TASK \
    --num_envs 4096 --seed 120 --run_name $RUN --max_iterations $N --resume --load_run $SRC --checkpoint model_$IT.pt \
    env.push_curriculum_start=1.0 env.lat_curriculum_start=1.0 env.lat_curriculum_iters=1.0 \
    agent.algorithm.lcp_coef=0.01 agent.algorithm.lcp_mode=mean \
    agent.algorithm.actor_freeze_updates=0 agent.algorithm.lr_init=1e-4 $FIMU > logs/t4/teacher_$RUN.log 2>&1
echo "TRAIN rc=$?" >> logs/t4/teacher_$RUN.log
for p in $(ps -eo pid,args | awk '$2=="python" && $3=="-u" && $4=="scripts/rsl_rl/train.py" {print $1}'); do kill -9 $p; done; sleep 10
R=$(ls -td $T/*_$RUN | head -1); C=$(ls $R/model_*.pt | sort -t_ -k2 -n | tail -1); tag=h24_fimu_$(basename $C .pt | cut -d_ -f2)
timeout -k 10 1500 python -u scripts/t4_lat_sweep.py --headless --task $TASK --checkpoint $C --tag $tag > logs/t4/latsweep/sweep_$tag.log 2>&1
pkill -f "^python -u scripts/t4_lat_sweep.py"; sleep 5
timeout -k 10 900 python -u scripts/t4_leg_eval.py --headless --task $TASK --checkpoint $C --tag $tag --hifi "transport_delay_range_ms=(40.0,90.0)" --set lat_curriculum_iters=0 > logs/t4/legs/eval_$tag.log 2>&1
pkill -f "^python -u scripts/t4_leg_eval.py"; echo "CHAIN DONE $C" >> logs/t4/teacher_$RUN.log
