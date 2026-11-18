#!/usr/bin/env bash
# Copy this app to the board. Nothing here starts it -- start it from App Lab (or arduino-app-cli) afterwards.
#   ./push_to_board.sh           copy to ~/ArduinoApps/t11_policy_app (refuses to overwrite an existing one)
#   PLEN_HOST=... PLEN_KEY=...   override the board address / key
set -eu
HOST=${PLEN_HOST:-192.168.0.173}; KEY=${PLEN_KEY:-$HOME/.ssh/id_ed25519_unoq}
HERE=$(cd "$(dirname "$0")" && pwd); DEST=/home/arduino/ArduinoApps/t11_policy_app
SSH="ssh -i $KEY -o ConnectTimeout=8 arduino@$HOST"
$SSH "[ ! -e $DEST ]" || { echo "!! $DEST already exists on the board -- move it away first"; exit 1; }
$SSH "arduino-app-cli app list 2>&1 | grep -q running" && echo "note: an app is running on the board (only one can run at a time)"
tar -C "$HERE" --exclude=push_to_board.sh --exclude=README.md --exclude=__pycache__ -czf - . | $SSH "mkdir -p $DEST && tar -xzf - -C $DEST"
echo "-- md5 check (local vs board)"
for f in python/main.py python/plen_pot_calibration.json python/plen_imu_mount.json sketch/sketch.ino python/champion/deploy_ref.npz python/champion_track3_nopot/deploy_ref.npz; do
  l=$(md5sum "$HERE/$f" | cut -c1-8); r=$($SSH "md5sum $DEST/$f" | cut -c1-8); [ "$l" = "$r" ] && echo "OK   $f" || echo "DIFF $f ($l vs $r)"
done
echo "next: start 'PLEN T11 Policy' in App Lab, then: plen_ctl.py ovs 0 ; plen_ctl.py preflight"
