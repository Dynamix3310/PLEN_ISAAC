#!/bin/bash
# Move finished run dirs from logs/rsl_rl to the D: drive, leaving a symlink so every old path still works.
# Skips symlinks, the live C-set runs, and the teacher set D resumes from. Copy, verify file count AND
# byte total, only then delete the local copy.
SRC=/home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2/logs/rsl_rl
DST=/mnt/windows-d/track2_logs/rsl_rl
cd $SRC
for d in */*/; do d=${d%/}
    [ -L "$d" ] && continue
    case "$d" in *symw_C*|*symw_D*|*2026-11-09_15-14-08_wide19_sym|*2026-11-10_*) continue;; esac
    mkdir -p $DST/$(dirname $d)
    rsync -rt "$d/" "$DST/$d/" || { echo "RSYNC FAIL $d"; continue; }
    n1=$(find "$d" -type f | wc -l); n2=$(find "$DST/$d" -type f | wc -l)
    b1=$(find "$d" -type f -printf "%s\n" | awk '{s+=$1} END {print s+0}')
    b2=$(find "$DST/$d" -type f -printf "%s\n" | awk '{s+=$1} END {print s+0}')
    if [ "$n1" = "$n2" ] && [ "$b1" = "$b2" ]; then
        rm -rf "$d" && ln -s "$DST/$d" "$d" && echo "moved $d ($n1 files, $((b1/1048576)) MB)"
    else echo "VERIFY FAIL $d: $n1/$n2 files $b1/$b2 bytes, local kept"; fi
done
df -h / | tail -1
