#!/bin/bash
# Build an on-robot bundle for a Track 4 TCN walker checkpoint (2026-11-16; copy of t3_make_bundle.sh).
#   scripts/t3_make_bundle.sh <checkpoint.pt> <bundle_name>
# Writes deploy/<bundle_name>/ with the names the board app expects (pi5_run.py, deploy_ref.npz,
# policy_fp32.onnx), then runs the board runner's own --parity and --dry-run against it locally.
set -e
cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4
source scripts/isaac_env.sh >/dev/null 2>&1
export PYTHONPATH=$PWD/source/PLEN_ISSAC
CK=$(readlink -f $1); NAME=$2; T3=${T3:-PLEN-Track4-Walk-StudentFT-v0}
EX=$(dirname $CK)/exported; B=deploy/$NAME; mkdir -p $B logs/t4/bundles
L=logs/t4/bundles/$NAME.log
# play.py's export writes policy.onnx for whichever checkpoint it played; make sure it is THIS one
timeout -k 10 900 python -u scripts/rsl_rl/play.py --task $T3 --headless --device cuda --num_envs 1 \
    --checkpoint $CK --dump_ref env.push_curriculum_start=1.0 > $L 2>&1 \
  || timeout -k 10 900 python -u scripts/rsl_rl/play.py --task $T3 --headless --device cuda --num_envs 1 \
    --checkpoint $CK --video --video_length 2 env.push_curriculum_start=1.0 >> $L 2>&1 || true
timeout -k 10 900 python -u scripts/track2_export_deploy.py --task $T3 --checkpoint $CK --device cuda \
    --push_scale 1.0 >> $L 2>&1
grep -E "ONNX parity|PARITY FAILED" $L
grep -q "PARITY FAILED" $L && { echo "BUNDLE $NAME: export parity FAILED"; exit 1; }
cp $EX/policy.onnx $B/policy_fp32.onnx
cp $EX/deploy_ref_track2.npz $B/deploy_ref.npz
cp $EX/deploy_contract.json $B/
# 512 samples are what --parity checks; the full 2048 x 2000 capture is 16 MB the board does not need
python3 -c "import numpy as np,sys; [np.save(sys.argv[2]+'/'+n, np.load(sys.argv[1]+'/'+n)[:512]) for n in ('obs_sample.npy','act_sample.npy','frame_sample.npy') if __import__('os').path.exists(sys.argv[1]+'/'+n)]" $EX $B
cp scripts/deploy_templates/t4_tcn_pi5_run.py $B/pi5_run.py
echo "checkpoint $CK" > $B/SOURCE.txt; md5sum $CK $B/policy_fp32.onnx >> $B/SOURCE.txt
(cd $B && python3 pi5_run.py --parity && python3 pi5_run.py --dry-run --duration 5) 2>&1 | grep -vE "^\s+clamp" | tail -12
echo "BUNDLE $NAME OK  $(du -sh $B | cut -f1)"
