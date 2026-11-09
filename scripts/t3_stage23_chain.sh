#!/bin/bash
# Track 3 stages 2 and 3 from a fixed stage-1 teacher, then close-up videos (2026-11-08).
# Run under `systemd-run --user` so it survives the editor session; videos at 960x540 (1280x720 OOMs).
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; mkdir -p $OUT/videos
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/chain.log; }
S1=logs/rsl_rl/plen_teacher/2026-11-07_18-36-11_wide19_phys_redo
T1CK=model_2499.pt
T2=PLEN-Track3-Stand-Wide19-Phys-Distill-v0
T3=PLEN-Track3-Stand-Wide19-Phys-StudentFT-v0

train() {  # train <log> <args...>; fails the chain on a non-zero exit or a traceback
    local L=$1; shift
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
        --num_envs 4096 --seed 0 --run_name wide19_phys "$@" > $L 2>&1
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

if [ -z "$SKIP_S2" ]; then  # SKIP_S2=1 reuses the newest stage-2 run (stage 3 OOM retry, 2026-11-08)
log "stage 2 distill, teacher $S1/$T1CK"
train logs/train_t3_wide19_phys_stage2.log --task $T2 --max_iterations 2000 --load_run $(basename $S1) --checkpoint $T1CK
fi
S2=$(ls -d logs/rsl_rl/plen_t3_student/*_wide19_phys | tail -1); S2CK=$(ls $S2/model_*.pt | sort -V | tail -1)
log "stage 2 done: $S2CK"

python scripts/rsl_rl/make_student_ft_init.py --student $S2CK --teacher $S1/$T1CK --critic_obs 100 \
    --out logs/rsl_rl/plen_t3_student_ft/00_init_wide19_phys/model_0.pt >> $OUT/chain.log 2>&1 || { log "FAIL: ft init"; exit 1; }

log "stage 3 fine-tune"
train logs/train_t3_wide19_phys_stage3.log --task $T3 --max_iterations 1500 --resume \
    --load_run 00_init_wide19_phys --checkpoint model_0.pt
S3=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_wide19_phys | tail -1); S3CK=$(ls $S3/model_*.pt | sort -V | tail -1)
log "stage 3 done: $S3CK"

closeup stage2_student $T2 $S2CK
closeup stage3_ft $T3 $S3CK
log "ALL DONE  stage1=$S1/$T1CK  stage2=$S2CK  stage3=$S3CK  disk $(df -h / | tail -1 | awk '{print $4}') free"
