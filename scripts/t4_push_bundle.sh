#!/bin/bash
# Push a Track 4 bundle (incl. the ARMS_ON / NOPOT switch files the track3 push script skips),
# make it the active champion, then restart the app ONCE and set ovs=0.
#   scripts/t4_push_bundle.sh deploy/plen_t4_slow32weak_11100
set -e
B=$(readlink -f $1); NAME=$(basename $B)
HOST=192.168.0.173; KEY=$HOME/.ssh/id_ed25519_unoq; APP=t10_walk_app
REMOTE=/home/arduino/ArduinoApps/$APP/python
ssh_() { ssh -i $KEY -o StrictHostKeyChecking=no -o ConnectTimeout=15 arduino@$HOST "$@"; }
PLEN_T3_BUNDLE=$B bash deploy/track3_push_to_board.sh push
EXTRA=""; for f in ARMS_ON NOPOT GAIT_PERIOD LFOOT_FAKE RFOOT_FAKE FOOT_AUTOFAKE steplat.json START_PHASE YAW_CLAMP; do [ -f $B/$f ] && EXTRA="$EXTRA $B/$f"; done
[ -n "$EXTRA" ] && scp -i $KEY -o StrictHostKeyChecking=no $EXTRA arduino@$HOST:$REMOTE/$NAME/ \
  && scp -i $KEY -o StrictHostKeyChecking=no $EXTRA arduino@$HOST:$REMOTE/champion/
# switch files absent from the bundle must not linger on the board (e.g. ARMS_ON from an arms-on bundle)
for f in ARMS_ON NOPOT GAIT_PERIOD LFOOT_FAKE RFOOT_FAKE FOOT_AUTOFAKE steplat.json START_PHASE YAW_CLAMP; do
  [ -f $B/$f ] || ssh_ "rm -f $REMOTE/$NAME/$f $REMOTE/champion/$f"
done
ssh_ "rm -f $REMOTE/champion/sweep.json; ls $REMOTE/champion; md5sum $REMOTE/champion/policy_fp32.onnx"
md5sum $B/policy_fp32.onnx
echo "== app stop/start (once) =="
ssh_ "arduino-app-cli app stop user:$APP; arduino-app-cli app start user:$APP" || true
for i in $(seq 1 30); do curl -s -m 5 http://$HOST:7091/api/state >/dev/null && break; sleep 3; done
curl -s -m 10 -X POST "http://$HOST:7091/api/pot?ovs=0"; echo
curl -s -m 10 http://$HOST:7091/api/state | python3 -c "import json,sys; s=json.load(sys.stdin); print({k:s.get(k) for k in ('ready','blockers','raw_len','err')})"
