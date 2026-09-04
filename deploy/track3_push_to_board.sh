#!/usr/bin/env bash
# Put the Track 3 bundle on the robot, or put the Track 2 champion back. One argument.
#
#   ./track3_push_to_board.sh push        copy the Track 3 bundle up and switch to it
#   ./track3_push_to_board.sh rollback    switch back to the Track 2 champion
#   ./track3_push_to_board.sh which       just report which bundle is currently active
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

case "${1:-}" in
  which) which_ ;;

  push)
    for f in deploy_ref.npz policy_fp32.onnx pi5_run.py; do
      [ -f "$LOCAL_T3/$f" ] || { echo "!! $LOCAL_T3/$f missing -- export the bundle first"; exit 1; }
    done
    echo "== 1. refusing to run while the control loop is live =="
    if curl -s -m 8 "http://$HOST:7091/api/state" | grep -q '"running": *true'; then
      echo "!! the control loop is RUNNING. POST /api/stop first."; exit 1
    fi
    echo "== 2. copying the Track 3 bundle to $REMOTE/champion_track3 =="
    ssh_ "mkdir -p $REMOTE/champion_track3"
    scp -i "$KEY" -o StrictHostKeyChecking=no \
        "$LOCAL_T3"/deploy_ref.npz "$LOCAL_T3"/policy_fp32.onnx "$LOCAL_T3"/pi5_run.py \
        "arduino@$HOST:$REMOTE/champion_track3/" || exit 1
    echo "== 3. verifying the copy byte for byte =="
    L=$(md5sum "$LOCAL_T3/deploy_ref.npz" | cut -d' ' -f1)
    R=$(ssh_ "md5sum $REMOTE/champion_track3/deploy_ref.npz | cut -d' ' -f1")
    [ "$L" = "$R" ] || { echo "!! md5 mismatch: local $L vs board $R"; exit 1; }
    echo "   deploy_ref.npz md5 $L  OK"
    L=$(md5sum "$LOCAL_T3/policy_fp32.onnx" | cut -d' ' -f1)
    R=$(ssh_ "md5sum $REMOTE/champion_track3/policy_fp32.onnx | cut -d' ' -f1")
    [ "$L" = "$R" ] || { echo "!! onnx md5 mismatch: local $L vs board $R"; exit 1; }
    echo "   policy_fp32.onnx md5 $L  OK"
    echo "== 4. swapping (the Track 2 champion is KEPT as champion_track2) =="
    ssh_ "set -e
          if [ -d $REMOTE/champion ] && [ ! -d $REMOTE/champion_track2 ]; then
            mv $REMOTE/champion $REMOTE/champion_track2
          elif [ -d $REMOTE/champion ]; then
            rm -rf $REMOTE/champion.prev && mv $REMOTE/champion $REMOTE/champion.prev
          fi
          cp -r $REMOTE/champion_track3 $REMOTE/champion"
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

  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
