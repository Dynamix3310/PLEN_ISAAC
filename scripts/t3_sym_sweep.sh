#!/bin/bash
# Overnight sweep 2026-11-10: fine-tune the symmetric champion (stage 3 model_799) with one knob
# turned per run, so each variant can be judged on the robot against a same-length control.
#   ctrl    unchanged weights (separates "more training" from "the knob")
#   smooth  joint jitter:   rew_action_smoothness x5 (-0.004 -> -0.02). NOT joint_velocities,
#           which made skating worse (memory jv-penalty-nearly-free).
#   soft    servo effort:   rew_joint_torques x4000 (-5e-5 -> -0.2). The term was 4e-6 per episode
#           against alive 3.0, i.e. switched off in practice; x4000 makes it ~0.5 % of alive.
#   upright body posture:   rew_base_rotation x3 (-2.5 -> -7.5), rew_lean_bias x2 (-80 -> -160)
#   combo   all three
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; mkdir -p $OUT/videos
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/sweep.log; }
T3=PLEN-Track3-Stand-Wide19-Phys-Sym-StudentFT-v0
BASE=2026-11-09_18-41-31_wide19_sym
IT=${IT:-300}
SM="env.rew_action_smoothness=-0.02"
SO="env.rew_joint_torques=-0.2"
UP="env.rew_base_rotation=-7.5 env.rew_lean_bias=-160.0"
declare -A V=( [ctrl]="" [smooth]="$SM" [soft]="$SO" [upright]="$UP" [combo]="$SM $SO $UP" )
ORDER=${ORDER:-"smooth soft upright combo ctrl"}

for n in $ORDER; do
    RN=sweep_$n; L=logs/train_t3_sweep_$n.log
    log "START $n ($IT iters) overrides: ${V[$n]:-none}"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
        --num_envs 4096 --seed 0 --run_name $RN --task $T3 --max_iterations $IT --resume \
        --load_run $BASE --checkpoint model_799.pt env.push_curriculum_start=1.0 ${V[$n]} > $L 2>&1
    rc=$?
    if [ $rc -ne 0 ] || grep -q Traceback $L; then log "FAIL $n rc=$rc"; continue; fi
    D=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_$RN | tail -1); CK=$(ls $D/model_*.pt | sort -V | tail -1)
    log "DONE $n: $CK"
    timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $T3 --headless --device cuda --num_envs 1 \
        --video --video_length 1500 --checkpoint $CK env.push_curriculum_start=1.0 env.viewer.origin_type=env \
        "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" "env.viewer.resolution=[960,540]" \
        > $OUT/videos/closeup_sweep_$n.log 2>&1
    mv $D/videos/play/rl-video-step-0.mp4 $OUT/videos/closeup_sweep_$n.mp4 2>/dev/null && log "video $n ok" || log "video $n FAILED"
    # keep only every 100th checkpoint plus the last; disk is tight
    for f in $D/model_*.pt; do k=$(basename $f .pt); k=${k#model_}; [ $((k % 100)) -ne 0 ] && [ "$f" != "$CK" ] && rm -f $f; done
done
log "SWEEP ALL DONE  disk $(df -h / | tail -1 | awk '{print $4}') free"
