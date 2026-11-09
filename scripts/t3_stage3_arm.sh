#!/bin/bash
# Stage-3 arm run (2026-11-09): resume the full-push student (model_1998) on the -Arm- task, where the
# instantaneous arm terms are waived for 1 s after each push. Push pinned at full scale. Hard stop 11:55.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; L=logs/train_t3_wide19_phys_stage3_arm.log
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/chain.log; }
T=PLEN-Track3-Stand-Wide19-Phys-StudentFT-Arm-v0
SRC=logs/rsl_rl/plen_t3_student_ft/2026-11-08_23-16-56_wide19_phys_fullpush
LEFT=$(( $(date -d "2026-11-09 11:55" +%s) - $(date +%s) ))
log "stage 3 arm run from $SRC/model_1998.pt, hard stop in ${LEFT}s"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout -s INT -k 60 $LEFT python -u scripts/rsl_rl/train.py --headless \
    --device cuda --num_envs 4096 --seed 0 --run_name wide19_phys_arm --task $T --max_iterations 4000 --resume \
    --load_run $(basename $SRC) --checkpoint model_1998.pt env.push_curriculum_start=1.0 > $L 2>&1
rc=$?; grep -q Traceback $L && { log "FAIL: $L rc=$rc"; exit 1; }
[ $rc -ne 0 ] && log "train exit rc=$rc (124 = hit the 11:55 stop)"
R=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_wide19_phys_arm | tail -1); CK=$(ls $R/model_*.pt | sort -V | tail -1)
log "arm run done: $CK"
timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $T --headless --device cuda --num_envs 1 \
    --video --video_length 1500 --checkpoint $PWD/$CK env.push_curriculum_start=1.0 env.viewer.origin_type=env \
    "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" "env.viewer.resolution=[960,540]" \
    > $OUT/videos/closeup_stage3_arm.log 2>&1
mv $R/videos/play/rl-video-step-0.mp4 $OUT/videos/closeup_stage3_arm.mp4 2>/dev/null && log "video stage3_arm ok" || log "video stage3_arm FAILED"
log "ALL DONE arm  $CK  disk $(df -h / | tail -1 | awk '{print $4}') free"
