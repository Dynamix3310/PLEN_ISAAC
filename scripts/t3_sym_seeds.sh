#!/bin/bash
# Paper-style multi-set retrain (2026-11-10 -> deadline 2026-11-11 09:00): every set runs ALL THREE
# stages FROM SCRATCH (stage 1 random init, the cfg's own push curriculum), with its own seed and
# its own reward knob, and ends in an on-robot bundle deploy/plen_t3sym_<tag>/.
#   A  seed 1  baseline weights               (paper: same recipe, different seed)
#   B  seed 2  smooth: rew_action_smoothness x5 (joint jitter; NOT joint_velocities, that backfired)
#   C  seed 3  combo:  smooth + rew_joint_torques -0.2 (servo effort; the term was ~0 before)
#              + rew_base_rotation x3, rew_lean_bias x2 (posture)
# ~9 h per set on the 8 GB GPU: stage 1 2500 it x ~6 s, stage 2 1000 it, stage 3 600 it x ~17 s.
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
OUT=logs/t3_chain; mkdir -p $OUT/videos
log() { echo "[$(date +%F' '%T)] $*" | tee -a $OUT/seeds.log; }
T1=PLEN-Track3-Stand-Wide19-Phys-Sym-v0
T2=PLEN-Track3-Stand-Wide19-Phys-Sym-Distill-v0
T3=PLEN-Track3-Stand-Wide19-Phys-Sym-StudentFT-v0
I1=${I1:-2500}; I2=${I2:-1000}; I3=${I3:-600}
SM="env.rew_action_smoothness=-0.02"
CO="$SM env.rew_joint_torques=-0.2 env.rew_base_rotation=-7.5 env.rew_lean_bias=-160.0"
SETS=${SETS:-"A B C"}
declare -A SEED=( [A]=1 [B]=2 [C]=3 ) TAG=( [A]=base [B]=smooth [C]=combo ) OVR=( [A]="" [B]="$SM" [C]="$CO" )

train() {  # train <log> <args...>  -> 0 ok, 1 failed
    local L=$1; shift
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/rsl_rl/train.py --headless --device cuda \
        --num_envs 4096 "$@" > $L 2>&1
    local rc=$?
    { [ $rc -ne 0 ] || grep -q Traceback $L; } && { log "FAIL: $L rc=$rc"; return 1; }
    return 0
}
prune() {  # prune <dir> <keep_every>: keep model_k for k % keep_every == 0, plus the last
    local D=$1 E=$2 last=$(ls $1/model_*.pt | sort -V | tail -1)
    for f in $D/model_*.pt; do k=$(basename $f .pt); k=${k#model_}
        [ $((k % E)) -ne 0 ] && [ "$f" != "$last" ] && rm -f $f; done
}

for s in $SETS; do
    RN=sym_${s}_${TAG[$s]}; SD=${SEED[$s]}; O=${OVR[$s]}
    log "=== SET $s ($RN) seed $SD overrides: ${O:-none}  disk $(df -h / | tail -1 | awk '{print $4}') free"
    train logs/train_t3_${RN}_s1.log --task $T1 --seed $SD --run_name $RN --max_iterations $I1 $O || continue
    S1=$(ls -d logs/rsl_rl/plen_teacher/*_$RN | tail -1); S1CK=$(ls $S1/model_*.pt | sort -V | tail -1)
    prune $S1 500; log "SET $s stage 1 done: $S1CK"
    train logs/train_t3_${RN}_s2.log --task $T2 --seed $SD --run_name $RN --max_iterations $I2 \
        --load_run $(basename $S1) --checkpoint $(basename $S1CK) env.push_curriculum_start=1.0 $O || continue
    S2=$(ls -d logs/rsl_rl/plen_t3_student/*_$RN | tail -1); S2CK=$(ls $S2/model_*.pt | sort -V | tail -1)
    prune $S2 100000; log "SET $s stage 2 done: $S2CK"
    python scripts/rsl_rl/make_student_ft_init.py --student $S2CK --teacher $S1CK --critic_obs 100 \
        --out logs/rsl_rl/plen_t3_student_ft/00_init_$RN/model_0.pt >> $OUT/seeds.log 2>&1 || { log "FAIL ft init $s"; continue; }
    train logs/train_t3_${RN}_s3.log --task $T3 --seed $SD --run_name $RN --max_iterations $I3 --resume \
        --load_run 00_init_$RN --checkpoint model_0.pt env.push_curriculum_start=1.0 $O || continue
    S3=$(ls -d logs/rsl_rl/plen_t3_student_ft/*_$RN | tail -1); S3CK=$(ls $S3/model_*.pt | sort -V | tail -1)
    prune $S3 100; log "SET $s stage 3 done: $S3CK"
    timeout -k 10 1200 python -u scripts/rsl_rl/play.py --task $T3 --headless --device cuda --num_envs 1 \
        --video --video_length 1500 --checkpoint $S3CK env.push_curriculum_start=1.0 env.viewer.origin_type=env \
        "env.viewer.eye=[0.55,-0.55,0.35]" "env.viewer.lookat=[0.0,0.0,0.12]" "env.viewer.resolution=[960,540]" \
        > $OUT/videos/closeup_$RN.log 2>&1
    mv $S3/videos/play/rl-video-step-0.mp4 $OUT/videos/closeup_$RN.mp4 2>/dev/null && log "video $s ok" || log "video $s FAILED"
    scripts/t3_make_bundle.sh $S3CK plen_t3sym_${s}_${TAG[$s]} >> $OUT/seeds.log 2>&1 \
        && log "BUNDLE $s ok: deploy/plen_t3sym_${s}_${TAG[$s]}" || log "BUNDLE $s FAILED"
    # milestone copy outside the worktree (memory: archive-before-worktree-delete)
    A=/home/dynamix/ws/PLEN_ISAAC/logs/stages/2026-11-10_t3_sym_seeds/$RN; mkdir -p $A
    cp $S1CK $S2CK $S3CK $A/ 2>/dev/null; cp -r $S3/params $A/ 2>/dev/null; cp $OUT/videos/closeup_$RN.mp4 $A/ 2>/dev/null
    log "SET $s DONE"
done
log "SEEDS ALL DONE  disk $(df -h / | tail -1 | awk '{print $4}') free"
