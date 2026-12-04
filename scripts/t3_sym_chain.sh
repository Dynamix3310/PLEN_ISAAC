#!/bin/bash
# Track 3 redone like Katayama et al. (2026-11-09): arms locked + symmetric data augmentation.
# Stage 1 warm-starts from the wide19 phys teacher, then stage 2 distill, stage 3 asymmetric PPO.
# A close-up video after every stage, so each one can be judged while the next trains.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; mkdir -p $OUT/videos
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/chain.log; }
RN=wide19_sym
T1=PLEN-Track3-Stand-Wide19-Phys-Sym-v0
T2=PLEN-Track3-Stand-Wide19-Phys-Sym-Distill-v0
T3=PLEN-Track3-Stand-Wide19-Phys-Sym-StudentFT-v0
I1=${I1:-1000}; I2=${I2:-1000}; I3=${I3:-800}

train() {  # train <log> <args...>
    local L=$1; shift
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
        --num_envs 4096 --seed 0 --run_name $RN "$@" env.push_curriculum_start=1.0 > $L 2>&1
    local rc=$?
    { [ $rc -ne 0 ] || grep -q Traceback $L; } && { log "FAIL: $L rc=$rc"; exit 1; }
}

closeup() {  # closeup <name> <task> <checkpoint>
    local dir=$(dirname $3)/videos/play
    timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $2 --headless --device cuda --num_envs 1 \
        --video --video_length 1500 --checkpoint $3 env.push_curriculum_start=1.0 env.viewer.origin_type=env \
        "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" "env.viewer.resolution=[960,540]" \
        > $OUT/videos/closeup_$1.log 2>&1
    mv $dir/rl-video-step-0.mp4 $OUT/videos/closeup_$1.mp4 2>/dev/null && log "video $1 ok" || log "video $1 FAILED"
}

log "SYM stage 1 teacher ($I1 iters, warm start from wide19_phys_redo/model_2499)"
train logs/train_t3_sym_stage1.log --task $T1 --max_iterations $I1 --resume \
    --load_run 2026-11-07_18-36-11_wide19_phys_redo --checkpoint model_2499.pt
S1=$(ls -d logs/rsl_rl/plen_teacher/*_$RN | tail -1); S1CK=$(ls $S1/model_*.pt | sort -V | tail -1)
log "SYM stage 1 done: $S1CK"
closeup sym_stage1_teacher $T1 $S1CK

log "SYM stage 2 distill ($I2 iters)"
train logs/train_t3_sym_stage2.log --task $T2 --max_iterations $I2 --load_run $(basename $S1) --checkpoint $(basename $S1CK)
S2=$(ls -d logs/rsl_rl/plen_t3_student/*_$RN | tail -1); S2CK=$(ls $S2/model_*.pt | sort -V | tail -1)
log "SYM stage 2 done: $S2CK"
closeup sym_stage2_student $T2 $S2CK

python scripts/rsl_rl/make_student_ft_init.py --student $S2CK --teacher $S1CK --critic_obs 100 \
    --out logs/rsl_rl/plen_t3_student_ft/00_init_$RN/model_0.pt >> $OUT/chain.log 2>&1 || { log "FAIL: ft init"; exit 1; }
log "SYM stage 3 fine-tune ($I3 iters)"
train logs/train_t3_sym_stage3.log --task $T3 --max_iterations $I3 --resume --load_run 00_init_$RN --checkpoint model_0.pt
S3=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_$RN | tail -1); S3CK=$(ls $S3/model_*.pt | sort -V | tail -1)
log "SYM stage 3 done: $S3CK"
closeup sym_stage3_ft $T3 $S3CK
log "SYM ALL DONE  stage1=$S1CK  stage2=$S2CK  stage3=$S3CK  disk $(df -h / | tail -1 | awk '{print $4}') free"
