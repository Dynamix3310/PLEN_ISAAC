#!/usr/bin/env bash
# Put the Track 3 bundle on the robot, or put the Track 2 champion back. One argument.
#
#   ./track3_push_to_board.sh push        copy the Track 3 bundle up and switch to it
#   ./track3_push_to_board.sh rollback    switch back to the Track 2 champion
#   ./track3_push_to_board.sh which       just report which bundle is currently active
#   ./track3_push_to_board.sh list        bundles already uploaded (each keeps its own folder)
#   ./track3_push_to_board.sh use NAME    make an already-uploaded bundle the active one (no copy)
#
# 2026-11-11: every bundle now lands in python/<bundle basename>/ and is KEPT there, so comparing
# C against 799 on the robot is `use plen_t3sym_C_combo` / `use plen_t3sym_s0_799` + app restart,
# not a re-upload. The contract, samples and README go up too, so `--parity` can run on the board.
#
# WHY A SWAP AND NOT AN OVERWRITE. The champion is the only GUI-verified, previously-deployed policy
# this project has, and it is the only thing a Track 3 result can be compared against ON THE ROBOT.
# Overwriting it would throw that away for no gain. So both bundles live on the board and `champion`
# is whichever one is currently in play -- the same pattern that kept `champion_track1/` around.
#
# THE PATH TRAP, from main.py's own comment: the app runs in a container whose `~` is /home/app, not
# the home an SSH session sees. A bundle scp'd to /home/arduino is INVISIBLE to the app. It has to
# land inside the app directory, which is what ~/ArduinoApps/<app>/python/ is.
set -u

HOST=${PLEN_HOST:-192.168.0.173}
KEY=${PLEN_KEY:-$HOME/.ssh/id_ed25519_unoq}
APP=${PLEN_APP:-t10_walk_app}
REMOTE=/home/arduino/ArduinoApps/$APP/python
LOCAL_T3=${PLEN_T3_BUNDLE:-/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2/deploy/plen_track3_nopot}
LOCAL_T3=${LOCAL_T3%/}
NAME=$(basename "$LOCAL_T3")
FILES="deploy_ref.npz policy_fp32.onnx pi5_run.py deploy_contract.json obs_sample.npy act_sample.npy frame_sample.npy SOURCE.txt README.md"

ssh_() { ssh -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=15 "arduino@$HOST" "$@"; }

which_() {
  echo "-- what is on the board --"
  ssh_ "ls -d $REMOTE/champion* 2>/dev/null; echo; \
        if [ -f $REMOTE/champion/deploy_ref.npz ]; then \
          echo -n 'active bundle md5: '; md5sum $REMOTE/champion/deploy_ref.npz | cut -d' ' -f1; \
        else echo 'no active bundle!'; fi"
  echo "-- local md5 for comparison --"
  [ -f "$LOCAL_T3/deploy_ref.npz" ] && echo -n "track3  : " && md5sum "$LOCAL_T3/deploy_ref.npz" | cut -d' ' -f1
  echo -n "track2  : "
  md5sum /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2/deploy/plen_track2_champion/deploy_ref.npz | cut -d' ' -f1
}

use_() {
  echo "== making $1 the active bundle (the old one is kept) =="
  ssh_ "set -e
        [ -f $REMOTE/$1/policy_fp32.onnx ] || { echo 'no $1 on the board -- push it first'; exit 1; }
        if [ -d $REMOTE/champion ] && [ ! -d $REMOTE/champion_track2 ]; then
          mv $REMOTE/champion $REMOTE/champion_track2
        elif [ -d $REMOTE/champion ]; then
          rm -rf $REMOTE/champion.prev && mv $REMOTE/champion $REMOTE/champion.prev
        fi
        cp -r $REMOTE/$1 $REMOTE/champion"
}

case "${1:-}" in
  which) which_ ;;

  list)
    ssh_ "cd $REMOTE && for d in */; do [ -f \$d/deploy_ref.npz ] && \
          echo \"\$(md5sum \$d/deploy_ref.npz | cut -c1-12)  \$d\"; done; true"
    ;;

  use)
    [ -n "${2:-}" ] || { echo "usage: $0 use <bundle name>"; exit 1; }
    if curl -s -m 8 "http://$HOST:7091/api/state" | grep -q '"running": *true'; then
      echo "!! the control loop is RUNNING. POST /api/stop first."; exit 1
    fi
    use_ "$2"
    echo "   restart the app: arduino-app-cli app stop/start user:$APP"
    which_
    ;;

  push)
    for f in deploy_ref.npz policy_fp32.onnx pi5_run.py; do
      [ -f "$LOCAL_T3/$f" ] || { echo "!! $LOCAL_T3/$f missing -- export the bundle first"; exit 1; }
    done
    echo "== 1. refusing to run while the control loop is live =="
    if curl -s -m 8 "http://$HOST:7091/api/state" | grep -q '"running": *true'; then
      echo "!! the control loop is RUNNING. POST /api/stop first."; exit 1
    fi
    echo "== 2. copying $NAME to $REMOTE/$NAME =="
    ssh_ "mkdir -p $REMOTE/$NAME"
    UP=""; for f in $FILES; do [ -f "$LOCAL_T3/$f" ] && UP="$UP $LOCAL_T3/$f"; done
    scp -i "$KEY" -o StrictHostKeyChecking=no $UP "arduino@$HOST:$REMOTE/$NAME/" || exit 1
    echo "== 3. verifying the copy byte for byte =="
    for f in deploy_ref.npz policy_fp32.onnx pi5_run.py; do
      L=$(md5sum "$LOCAL_T3/$f" | cut -d' ' -f1)
      R=$(ssh_ "md5sum $REMOTE/$NAME/$f | cut -d' ' -f1")
      [ "$L" = "$R" ] || { echo "!! $f md5 mismatch: local $L vs board $R"; exit 1; }
      echo "   $f md5 $L  OK"
    done
    use_ "$NAME"
    echo "== 5. restart the app so it re-reads the bundle =="
    echo "   arduino-app-cli app stop  user:$APP"
    echo "   arduino-app-cli app start user:$APP     (~40 s, reflashes the sketch)"
    echo "   then CHECK: POST /api/pot   -- t10_set_pot times out intermittently and silently"
    echo "               falls back to the sketch default ovs=4, which is ~2x the shake."
    which_
    ;;

  rollback)
    echo "== switching back to the Track 2 champion =="
    ssh_ "set -e
          [ -d $REMOTE/champion_track2 ] || { echo 'no champion_track2 on the board!'; exit 1; }
          rm -rf $REMOTE/champion && cp -r $REMOTE/champion_track2 $REMOTE/champion"
    echo "   restart the app: arduino-app-cli app stop/start user:$APP"
    which_
    ;;

  *) sed -n '2,19p' "$0"; exit 1 ;;
esac
