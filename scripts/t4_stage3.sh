#!/bin/bash
# Track 4 stage 3: PPO fine-tune of the TCN student (actor) + teacher critic, mirror loss on
# (operator OK 2026-11-16: 5000 iterations first, paper runs 25000). Then a close-up video.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
S1CK=${S1CK:-logs/rsl_rl/plen_t4_teacher/2026-11-13_14-00-27_t4_teacher_gait58/model_19999.pt}
S2CK=${S2CK:-logs/rsl_rl/plen_t4_student/2026-11-15_22-19-56_t4_student15k/model_14998.pt}
I3=${I3:-5000}; RN=${RUN:-t4_ft}; L=${LOG:-logs/t4/ft.log}
INIT=logs/rsl_rl/plen_t4_student_ft/00_init_$RN
if [ -z "$RESUME_RUN" ]; then
    python scripts/rsl_rl/make_student_ft_init.py --student $S2CK --teacher $S1CK --critic_obs 102 \
        --out $INIT/model_0.pt > logs/t4/ft_init.log 2>&1 || { echo "FAIL ft init" >> $L; exit 1; }
    LR=00_init_$RN; LC=model_0.pt
else
    LR=$RESUME_RUN; LC=$RESUME_CK
fi
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
    --task ${TASK3:-PLEN-Track4-Walk-StudentFT-v0} --num_envs 4096 --max_iterations $I3 --seed ${SEED:-1} --run_name $RN \
    --resume --load_run $LR --checkpoint $LC env.push_curriculum_start=1.0 > $L 2>&1
rc=$?
{ [ $rc -ne 0 ] || grep -q Traceback $L; } && { echo "FAIL rc=$rc" >> $L; exit 1; }
S3=$(ls -d logs/rsl_rl/plen_t4_student_ft/*_$RN | grep -v 00_init | tail -1); S3CK=$(ls $S3/model_*.pt | sort -V | tail -1)
timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task ${TASK3:-PLEN-Track4-Walk-StudentFT-v0} --headless --device cuda \
    --num_envs 1 --video --video_length 1500 --checkpoint $PWD/$S3CK env.push_curriculum_start=1.0 \
    env.viewer.origin_type=env "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" \
    "env.viewer.resolution=[960,540]" > logs/t4/video_ft.log 2>&1
cp $S3/videos/play/rl-video-step-0.mp4 logs/t4/${RN}_final.mp4 && echo "STAGE3 DONE $S3CK" >> $L
