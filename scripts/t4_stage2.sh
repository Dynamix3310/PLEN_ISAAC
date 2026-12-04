#!/bin/bash
# Track 4 stage 2: TCN student distilled from teacher t4_teacher_gait58/model_19999 (operator OK 2026-11-15),
# Resume an earlier student instead (operator, 2026-11-15: extend to 15000 like the paper):
#   TEXP=plen_t4_student T1RUN=<student run> T1CK=model_1999.pt I2=13000 RUN=t4_student15k LOG=logs/t4/student15k.log
# then a close-up video of the final student.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
T1RUN=${T1RUN:-2026-11-13_14-00-27_t4_teacher_gait58}; T1CK=${T1CK:-model_19999.pt}
I2=${I2:-2000}; RN=${RUN:-t4_student}
L=${LOG:-logs/t4/student.log}
PLEN_TEACHER_EXP=${TEXP:-plen_t4_teacher} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
    --task ${TASK2:-PLEN-Track4-Walk-Distill-v0} --num_envs 4096 --max_iterations $I2 --seed ${SEED:-1} --run_name $RN \
    --load_run $T1RUN --checkpoint $T1CK env.push_curriculum_start=1.0 > $L 2>&1
rc=$?
{ [ $rc -ne 0 ] || grep -q Traceback $L; } && { echo "FAIL rc=$rc" >> $L; exit 1; }
S2=$(ls -d logs/rsl_rl/plen_t4_student/*_$RN | tail -1); S2CK=$(ls $S2/model_*.pt | sort -V | tail -1)
timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task ${TASK2:-PLEN-Track4-Walk-Distill-v0} --headless --device cuda \
    --num_envs 1 --video --video_length 1500 --checkpoint $PWD/$S2CK env.push_curriculum_start=1.0 \
    env.viewer.origin_type=env "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" \
    "env.viewer.resolution=[960,540]" > logs/t4/video_student.log 2>&1
cp $S2/videos/play/rl-video-step-0.mp4 logs/t4/${RN}_final.mp4 && echo "STAGE2 DONE $S2CK" >> $L
