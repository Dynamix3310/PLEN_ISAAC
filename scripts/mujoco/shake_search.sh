#!/bin/bash
# 2026-11-29 operator: search MuJoCo for OTHER parameter sets that reproduce the real 6-7 Hz shake.
# Reference = h24 model_9048 (deploy/plen_t4_noarm_h24_9048), the bundle that shook on the robot
# (|dcmd| 1.57-1.83 deg/step, 5-9 Hz share 0.68-0.78, peak 5.9-7.0 Hz).
#   shake_search.sh grid  <bundle> <outdir>   stall x pband x delay
#   shake_search.sh other <bundle> <outdir>   ground friction / joint friction / contact solref /
#                                             torque scale / IMU noise around two shaking centres
#   shake_search.sh cells <bundle> <outdir> <cellfile>   one "st pb dl fr jf ts an gn solref" per line
# Each cell: 2 seeds x 10 s walk, trace -> scripts/mujoco/osc_cells.py <outdir>.
W=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track4; cd $W || exit 1
MJ=/home/dynamix/venvs/mj/bin/python; MODE=$1 B=$2 O=$3; mkdir -p $O
J=$O/jobs.txt; : > $J
add() { echo "$*" >> $J; }      # st pb dl fr jf ts an gn solref(- or "a b")
if [ $MODE = grid ]; then
  for st in 0.12 0.14 0.16 0.18 0.20 0.22 0.25; do for pb in 0.04 0.06 0.08 0.10 0.12 0.14 0.18; do
    for dl in 15 25 40 55 70 90; do add $st $pb $dl 0.65 0.0115 0.9 0.05 0.01 -; done; done; done
elif [ $MODE = other ]; then
  for c in "0.20 0.10 40" "0.16 0.08 40" "0.14 0.12 55"; do read st pb dl <<< "$c"
    for fr in 0.3 0.45 1.0; do add $st $pb $dl $fr 0.0115 0.9 0.05 0.01 -; done
    for jf in 0.0 0.005 0.025 0.05; do add $st $pb $dl 0.65 $jf 0.9 0.05 0.01 -; done
    for ts in 0.7 1.1 1.3; do add $st $pb $dl 0.65 0.0115 $ts 0.05 0.01 -; done
    for n in "0.5 0.1" "2.0 0.5"; do read an gn <<< "$n"; add $st $pb $dl 0.65 0.0115 0.9 $an $gn -; done
    for sr in "0.005_1" "0.01_1" "0.04_1" "0.02_0.5" "0.02_2"; do add $st $pb $dl 0.65 0.0115 0.9 0.05 0.01 $sr; done
  done
else
  grep -v '^#' $4 | grep -v '^\s*$' > $J
fi
run() { read st pb dl fr jf ts an gn sr <<< "$*"
  n=s${st}_p${pb}_f${fr}_j${jf}_t${ts}_n${an}-${gn}_r${sr}
  extra=""; [ "$sr" != - ] && extra="--solref ${sr/_/ }"
  SIM2SIM_TRACE=$O/$n.npz timeout 900 nice -n 15 $MJ scripts/mujoco/sim2sim.py --bundle $B --seeds 2 --walk-s 10 --quiet --vx ${VX:-0.015} \
    --delays $dl --stall $st --pband $pb --friction $fr --joint-friction $jf --torque-scale $ts --acc-noise $an --gyro-noise $gn \
    $extra --out $O/${n}_d${dl}_sum.json > /dev/null 2>> $O/errors.log; }
export -f run; export MJ B O VX
xargs -P 8 -I{} bash -c 'run {}' < $J
$MJ scripts/mujoco/osc_cells.py $O > $O/cells.txt 2>&1
echo "done $(wc -l < $J) cells -> $O/cells.txt"
