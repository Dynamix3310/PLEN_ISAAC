#!/bin/bash
# Loop-latency measurement on the robot (2026-11-29). ASK THE OPERATOR BEFORE RUNNING: it pushes this
# bundle to the board (restarts the app ONCE) and drives one knee in a square wave.
#   deploy/plen_t4_steplat/run_steplat.sh [deg=6] [joint=r_knee_r_shin] [secs=40] [imu=rg]
# Robot must be HUNG (feet off the floor), servo power on. Policy does NOT run.
set -e
cd "$(dirname "$0")/../.."
DEG=${1:-6} JOINT=${2:-r_knee_r_shin} SECS=${3:-40} IMU=${4:-rg}
B=deploy/plen_t4_steplat; HOST=192.168.0.173; KEY=$HOME/.ssh/id_ed25519_unoq
REMOTE=/home/arduino/ArduinoApps/t10_walk_app/python/champion
echo "{\"deg\": $DEG, \"period_s\": 1.0, \"secs\": $SECS, \"joints\": [\"$JOINT\"]}" > $B/steplat.json
read -p "Robot hung, feet free, servo power ON? push + run ${DEG} deg on $JOINT for ${SECS}s [y/N] " ok; [ "$ok" = y ] || exit 1
bash scripts/t4_push_bundle.sh $B
ssh -i $KEY arduino@$HOST "rm -f $REMOTE/steplat_log.npz"
curl -s -m 10 -X POST http://$HOST:7091/api/start; echo
for i in $(seq $((SECS + 5))); do sleep 1; done
curl -s -m 10 -X POST http://$HOST:7091/api/stop; echo
OUT=logs/t4/steplat; mkdir -p $OUT; F=$OUT/real_${JOINT}_${DEG}deg_$(date +%m%d_%H%M).npz
scp -i $KEY arduino@$HOST:$REMOTE/steplat_log.npz $F || { echo "!! log not found in $REMOTE -- look inside the app container"; exit 1; }
/home/dynamix/venvs/mj/bin/python $B/steplat_analyze.py $F --imu $IMU --json ${F%.npz}.json
echo "lookup (MuJoCo, same protocol): see $B/README.md table"
