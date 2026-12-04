#!/bin/bash
# Track 3 three-stage chain, unattended (2026-11-06 overnight): stage 1 is already running.
# waits for it -> video -> stage 2 distill -> FT-init merge -> stage 3 fine-tune -> videos.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; mkdir -p $OUT
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/chain.log; }

# wait_train <task> <train-log> <run-dir-glob> <last-iter>
wait_train() {
    local task=$1 L=$2 glob=$3 last=$4
    while true; do
        local dir=$(ls -d $glob 2>/dev/null | tail -1)
        if [ -n "$dir" ] && [ -f "$dir/model_$last.pt" ]; then break; fi
        if grep -q Traceback "$L" 2>/dev/null; then log "FAIL: traceback in $L"; exit 1; fi
        if ! pgrep -f "train.py --task $task " >/dev/null; then
            sleep 30; dir=$(ls -d $glob 2>/dev/null | tail -1)
            [ -n "$dir" ] && [ -f "$dir/model_$last.pt" ] && break
            log "FAIL: $task died without model_$last.pt"; exit 1
        fi
        sleep 60
    done
    sleep 90  # Isaac can hang after the final save; kill it if so
    pgrep -f "train.py --task $task " >/dev/null && { log "killing hung $task"; pkill -9 -f "train.py --task $task "; sleep 10; }
    log "done: $dir/model_$last.pt"
}

video() {  # video <task> <experiment-load-args...>
    local task=$1; shift
    timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $task --headless --device cuda --num_envs 4 \
        --video --video_length 1500 "$@" > $OUT/video_$task.log 2>&1
    log "video $task rc=$? -> $(grep -o 'video_folder[^,]*' $OUT/video_$task.log | head -1)"
    pkill -9 -f "play.py --task $task " 2>/dev/null
}

T1=PLEN-Track3-Stand-Wide19-Phys-v0
T2=PLEN-Track3-Stand-Wide19-Phys-Distill-v0
T3=PLEN-Track3-Stand-Wide19-Phys-StudentFT-v0

log "waiting for stage 1"
wait_train $T1 logs/train_t3_wide19_phys_stage1.log "logs/rsl_rl/plen_teacher/*_wide19_phys" 2499
S1=$(basename $(ls -d logs/rsl_rl/plen_teacher/*_wide19_phys | tail -1))
: video $T1 --checkpoint logs/rsl_rl/plen_teacher/$S1/model_2499.pt

log "stage 2 distill, teacher $S1/model_2499.pt"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --task $T2 --headless --device cuda --num_envs 4096 --max_iterations 2000 \
    --seed 0 --run_name wide19_phys --load_run $S1 --checkpoint model_2499.pt > logs/train_t3_wide19_phys_stage2.log 2>&1 &
sleep 60
wait_train $T2 logs/train_t3_wide19_phys_stage2.log "logs/rsl_rl/plen_t3_student/*_wide19_phys" 1999
S2=$(basename $(ls -d logs/rsl_rl/plen_t3_student/*_wide19_phys | tail -1))

python scripts/rsl_rl/make_student_ft_init.py --student logs/rsl_rl/plen_t3_student/$S2/model_1999.pt \
    --teacher logs/rsl_rl/plen_teacher/$S1/model_2499.pt --critic_obs 100 \
    --out logs/rsl_rl/plen_t3_student_ft/00_init_wide19_phys/model_0.pt >> $OUT/chain.log 2>&1 || { log "FAIL: ft init"; exit 1; }

log "stage 3 fine-tune"
python -u scripts/rsl_rl/train.py --task $T3 --headless --device cuda --num_envs 4096 --max_iterations 1500 \
    --seed 0 --run_name wide19_phys --resume --load_run 00_init_wide19_phys --checkpoint model_0.pt \
    > logs/train_t3_wide19_phys_stage3.log 2>&1 &
sleep 60
wait_train $T3 logs/train_t3_wide19_phys_stage3.log "logs/rsl_rl/plen_t3_student_ft/*_wide19_phys" 1499
S3=$(basename $(ls -d logs/rsl_rl/plen_t3_student_ft/*_wide19_phys | tail -1))

video $T2 --checkpoint logs/rsl_rl/plen_t3_student/$S2/model_1999.pt
video $T3 --checkpoint logs/rsl_rl/plen_t3_student_ft/$S3/model_1499.pt
log "ALL DONE  stage1=$S1  stage2=$S2  stage3=$S3   disk: $(df -h / | tail -1 | awk '{print $4}') free"
