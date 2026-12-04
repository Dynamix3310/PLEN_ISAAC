#!/bin/bash
# Track 4 LCP night run (operator 2026-11-23 ~03:00: decide the direction, train until 12:30, robot test after).
# PPO + Lipschitz gradient penalty (lambda 0.002, agents/ppo_lcp.py) on the weak-servo task, resumed
# from slow32weak model_11100 (robust in weak sim, 1.4 falls/env-min, but shook on the robot),
# full push pinned. Training stops at 11:30; then jitter/fall metrics, robot bundle, GUI.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
cd $W || exit 1
CL=logs/t4/lcp_chain.log
log() { echo "$(date '+%F %T') $*" >> $CL; }
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
LAMBDA=${LAMBDA:-0.01}; MODE=${MODE:-mean}; RUN=${RUN:-t4_teacher_lcpm}
SECS=$(( $(date -d "today 11:30" +%s) - $(date +%s) ))
log "LCP $MODE lambda $LAMBDA from slow32weak model_11100, training for ${SECS}s (until 11:30)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True timeout -s INT -k 120 $SECS python -u scripts/rsl_rl/train.py --headless --device cuda \
    --task PLEN-Track4-Walk-Slow32Weak-LCP-v0 --num_envs 4096 --max_iterations 8000 --seed 1 \
    --run_name $RUN --resume --load_run 2026-11-22_21-17-27_t4_teacher_slow32weak \
    --checkpoint model_11100.pt env.push_curriculum_start=1.0 agent.algorithm.lcp_coef=$LAMBDA agent.algorithm.lcp_mode=$MODE \
    > logs/t4/teacher_$RUN.log 2>&1
log "training ended rc=$?"
pkill -f "^python -u scripts/rsl_rl/train.py" 2>/dev/null; sleep 20
R=$(ls -d logs/rsl_rl/plen_t4_teacher/*_$RUN | tail -1)
CK=$(ls $R/model_*.pt | sort -V | tail -1); N=$(basename $CK .pt | sed 's/model_//')
log "final $CK"
# jitter metric, same as the 6800/8500/11100 table (weak servo, vx 0.015, 30 s)
timeout -k 10 600 python -u scripts/t4_simA.py --headless --task PLEN-Track4-Walk-Slow32Weak-v0 --checkpoint $CK \
    --vx 0.015 --secs 30 --out logs/t4/realA/jitter_weak_lcp$N.json > logs/t4/realA/jitter_lcp$N.log 2>&1
pkill -f "^python -u scripts/t4_simA.py" 2>/dev/null; sleep 5
timeout -k 10 900 python -u scripts/t4_slew_eval.py --headless --task PLEN-Track4-Walk-Slow32Weak-v0 --checkpoint $CK \
    --limits inf --num_envs 512 --steps 2000 > logs/t4/realA/slew_lcp${N}_weak.log 2>&1
pkill -f "^python -u scripts/t4_slew_eval.py" 2>/dev/null; sleep 5
grep -E "^\[SLEW\]|^\[STAND\]" logs/t4/realA/slew_lcp${N}_weak.log >> $CL
systemd-run --user --unit=t4-bundle-lcp --collect --wait -p MemoryMax=8G --working-directory=$PWD \
    --setenv=T3=PLEN-Track4-Walk-Slow32Weak-v0 /bin/bash scripts/t4_make_bundle.sh $PWD/$CK plen_t4_lcp_$N >> $CL 2>&1
cp deploy/plen_t4_slow32_teacher_6800/{ARMS_ON,NOPOT} deploy/plen_t4_lcp_$N/ 2>/dev/null
log "bundle deploy/plen_t4_lcp_$N"
DISPLAY=:0 XAUTHORITY=${XAUTH:-} WAYLAND_DISPLAY=wayland-0 nohup python -u scripts/rsl_rl/play.py \
    --task PLEN-Track4-Walk-Slow32Weak-v0 --device cuda --num_envs 16 --checkpoint $PWD/$CK \
    env.push_curriculum_start=1.0 > logs/t4/play_lcp_gui.log 2>&1 &
log "CHAIN DONE"
