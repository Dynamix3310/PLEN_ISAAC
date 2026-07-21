#!/usr/bin/env bash
# T1 -- what is this board, actually?
# Run on the UNO Q Linux side. Read-only, touches nothing.
#
#   bash t1_sysinfo.sh | tee t1_sysinfo.txt
#
# What matters:
#   * uname -m must be aarch64. A 32-bit (armv7l) userland means no onnxruntime wheel -> stop here.
#   * MemTotal tells you whether this is the 2 GB or the 4 GB variant.
#   * python3 must be >= 3.8 and glibc >= 2.28 or the manylinux wheel will not install.

set -u

hr() { printf '\n===== %s =====\n' "$1"; }

hr "kernel / arch"
uname -a
echo "arch: $(uname -m)   (want: aarch64)"

hr "distro"
cat /etc/os-release 2>/dev/null | grep -E '^(NAME|VERSION|ID)=' || echo "(no /etc/os-release)"

hr "cpu"
lscpu 2>/dev/null | grep -E 'Model name|Architecture|CPU\(s\)|MHz|Flags' || cat /proc/cpuinfo
echo
echo "-- fp16 arithmetic check --"
if grep -qw asimdhp /proc/cpuinfo; then
  echo "asimdhp PRESENT -> native fp16 arithmetic, policy_fp16.onnx is worth benchmarking"
else
  echo "asimdhp ABSENT  -> no native fp16 (expected on Cortex-A53). Use policy_fp32.onnx."
fi

hr "memory"
grep -E 'MemTotal|MemAvailable|SwapTotal' /proc/meminfo

hr "python / glibc"
python3 -V 2>&1
python3 -c "import sys; print('exe:', sys.executable)" 2>/dev/null
ldd --version 2>&1 | head -1
pip3 -V 2>&1 || echo "(pip3 missing: sudo apt install python3-pip)"

hr "cpu governor / frequency"
for p in /sys/devices/system/cpu/cpu*/cpufreq; do
  [ -d "$p" ] || continue
  printf '%s  gov=%s cur=%s max=%s\n' \
    "$(basename "$(dirname "$p")")" \
    "$(cat "$p/scaling_governor" 2>/dev/null)" \
    "$(cat "$p/scaling_cur_freq" 2>/dev/null)" \
    "$(cat "$p/scaling_max_freq" 2>/dev/null)"
done
echo "(governor 'powersave' or 'schedutil' at idle is normal; T3 checks it under load)"

hr "thermal zones"
for z in /sys/class/thermal/thermal_zone*; do
  [ -d "$z" ] || continue
  printf '%s  type=%-24s temp=%s\n' "$(basename "$z")" \
    "$(cat "$z/type" 2>/dev/null)" "$(cat "$z/temp" 2>/dev/null)"
done
echo "(temps are milli-degC. Note the idle baseline; T3 compares against it.)"

hr "serial devices (candidates for the MCU bridge)"
ls -l /dev/tty{ACM,USB,AMA,S}* 2>/dev/null || echo "(none of the usual names)"
echo "-- anything else that smells like an MCU link --"
ls /dev | grep -iE 'rpmsg|bridge|mcu|stm|monitor' || echo "(nothing)"

hr "i2c buses"
ls -l /dev/i2c-* 2>/dev/null || echo "(no /dev/i2c-*: either not exposed to Linux, or i2c-dev module not loaded)"
echo "try: sudo modprobe i2c-dev   then re-check"

hr "gpio chips"
ls /dev/gpiochip* 2>/dev/null || echo "(none)"

hr "power / usb"
cat /sys/class/power_supply/*/type /sys/class/power_supply/*/online 2>/dev/null || echo "(no power_supply nodes)"

echo
echo "T1 done. Keep this output -- T3 needs the idle temperature and the governor names."
