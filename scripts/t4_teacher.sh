#!/bin/bash
# Track 4 stage 1: PPO teacher, 20000 iterations (operator, 2026-11-12). logs/rsl_rl -> D drive.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True exec python -u scripts/rsl_rl/train.py --headless --device cuda \
    --task ${TASK:-PLEN-Track4-Walk-v0} --num_envs 4096 --max_iterations ${I1:-20000} --seed ${SEED:-1} \
    --run_name ${RUN:-t4_teacher} ${EXTRA_ARGS} > ${LOG:-logs/t4/teacher.log} 2>&1
