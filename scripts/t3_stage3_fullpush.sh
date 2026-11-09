#!/bin/bash
# Stage-3 top-up at full push (2026-11-08): the stage-3 resume restarted the push curriculum at 0.45,
# so 1500 iterations only reached 0.86. 500 more iterations from model_1499 with the curriculum pinned at 1.0.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; L=logs/train_t3_wide19_phys_stage3_fullpush.log
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/chain.log; }
T3=PLEN-Track3-Stand-Wide19-Phys-StudentFT-v0
S3=logs/rsl_rl/plen_t3_student_ft/2026-11-08_19-04-42_wide19_phys
log "stage 3 full-push top-up from $S3/model_1499.pt"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
    --num_envs 4096 --seed 0 --run_name wide19_phys_fullpush --task $T3 --max_iterations 500 --resume \
    --load_run $(basename $S3) --checkpoint model_1499.pt env.push_curriculum_start=1.0 > $L 2>&1
rc=$?; { [ $rc -ne 0 ] || grep -q Traceback $L; } && { log "FAIL: $L rc=$rc"; exit 1; }
R=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_wide19_phys_fullpush | tail -1); CK=$(ls $R/model_*.pt | sort -V | tail -1)
log "top-up done: $CK"
timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $T3 --headless --device cuda --num_envs 1 \
    --video --video_length 1500 --checkpoint $CK env.push_curriculum_start=1.0 env.viewer.origin_type=env \
    "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" "env.viewer.resolution=[960,540]" \
    > $OUT/videos/closeup_stage3_fullpush.log 2>&1
mv $R/videos/play/rl-video-step-0.mp4 $OUT/videos/closeup_stage3_fullpush.mp4 2>/dev/null && log "video stage3_fullpush ok" || log "video stage3_fullpush FAILED"
log "ALL DONE top-up  $CK  disk $(df -h / | tail -1 | awk '{print $4}') free"
