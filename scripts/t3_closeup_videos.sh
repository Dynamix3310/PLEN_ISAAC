#!/bin/bash
# Close-up videos of the three Track 3 stages, recorded after t3_three_stage_chain.sh finishes
# (the GPU is full while it trains). Camera sits ~0.9 m from env 0's origin instead of the
# default 7.5 m world view, where the robot is ~15 px tall.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain/videos; mkdir -p $OUT
log() { echo "[$(date +%F' '%T)] $*" | tee -a logs/t3_chain/chain.log; }

until grep -qE "ALL DONE|FAIL" <(tail -1 logs/t3_chain/chain.log); do sleep 60; done
tail -1 logs/t3_chain/chain.log | grep -q FAIL && { log "closeup: chain failed, skipping"; exit 1; }

# origin_type=asset_root needs asset_name, which hydra refuses to override (field typed None); with one env the robot stays near its env origin anyway
CAM="env.viewer.origin_type=env env.viewer.eye=[0.55,-0.55,0.35] env.viewer.lookat=[0.0,0.0,0.12]"

closeup() {  # closeup <name> <task> <checkpoint>
    local name=$1 task=$2 ckpt=$3 dir=$(dirname $3)/videos/play
    # keep the chain's wide-view video, play.py would overwrite it
    [ -f $dir/rl-video-step-0.mp4 ] && mv $dir/rl-video-step-0.mp4 $OUT/wide_$name.mp4
    timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $task --headless --device cuda --num_envs 1 \
        --video --video_length 1500 --checkpoint $ckpt $CAM > $OUT/closeup_$name.log 2>&1
    if [ -f $dir/rl-video-step-0.mp4 ]; then
        mv $dir/rl-video-step-0.mp4 $OUT/closeup_$name.mp4; log "closeup $name -> $OUT/closeup_$name.mp4"
    else
        log "closeup $name FAILED, see $OUT/closeup_$name.log"
    fi
}

S1=$(ls -d logs/rsl_rl/plen_teacher/*_wide19_phys | tail -1)
S2=$(ls -d logs/rsl_rl/plen_t3_student/*_wide19_phys | tail -1)
S3=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_wide19_phys | tail -1)
: closeup stage1_teacher PLEN-Track3-Stand-Wide19-Phys-v0 $S1/model_2499.pt
closeup stage2_student PLEN-Track3-Stand-Wide19-Phys-Distill-v0 $S2/model_1999.pt
closeup stage3_ft PLEN-Track3-Stand-Wide19-Phys-StudentFT-v0 $S3/model_1499.pt
log "closeups done"
