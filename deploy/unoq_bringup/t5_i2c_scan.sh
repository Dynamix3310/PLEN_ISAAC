#!/usr/bin/env bash
# T5 -- which side owns I2C, and how many buses are there really?
#
#   sudo bash t5_i2c_scan.sh
#
# The UNO Q plan says "one I2C bus, so add a TCA9548A". Verify that before buying the mux: if the
# Linux side exposes a second usable bus on the headers, the ESP32-style dual-bus wiring works and
# the mux is unnecessary.
#
# Safe to run with nothing attached -- an empty scan still tells you which buses exist.
# With devices attached, expect: PCA9685 0x40, MPU6050 0x68 (0x69 if AD0 high), TCA9548A 0x70.

set -u

command -v i2cdetect >/dev/null || { echo "install first: sudo apt install i2c-tools"; exit 1; }
sudo modprobe i2c-dev 2>/dev/null

buses=$(ls /dev/i2c-* 2>/dev/null)
if [ -z "$buses" ]; then
  echo "No /dev/i2c-* nodes."
  echo "That most likely means the header I2C is wired to the STM32, not to Linux -- which is what"
  echo "the plan assumes anyway (the MCU owns real-time IO). Scan from an MCU sketch instead."
  exit 0
fi

echo "== buses visible to Linux =="
i2cdetect -l

# Count how many addresses answer. A bus where (almost) everything answers is not a real device
# bus -- on the UNO Q, /dev/i2c-2 is the anx7625 display-bridge AUX channel and it ACKs every
# address. Writing to such a bus is meaningless at best, so classify before touching anything.
responders() {
  i2cdetect -y -r "$1" 2>/dev/null | sed -n '2,$p' \
    | tr ' ' '\n' | grep -cE '^[0-9a-f]{2}$|^UU$'
}

declare -A BUS_KIND
for dev in $buses; do
  n="${dev##*/i2c-}"
  echo
  echo "== bus $n =="
  # -y: no interactive confirm. Read-only address probe.
  i2cdetect -y -r "$n" 2>&1
  c=$(responders "$n")
  if [ "$c" -gt 32 ]; then
    BUS_KIND[$n]="BOGUS"
    echo ">> $c/112 addresses answer -- this is NOT a device bus (display AUX or similar). Ignore it."
  elif [ "$c" -eq 0 ]; then
    BUS_KIND[$n]="FREE"
    echo ">> empty: a candidate free bus. Attach a known device (PCA9685 0x40 / MPU6050 0x68) to confirm it reaches the pins."
  else
    BUS_KIND[$n]="INUSE"
    echo ">> $c device(s). 'UU' means an in-kernel driver already owns that address -- internal bus, not yours."
  fi
done

echo
echo "Interpretation:"
echo "  * 2+ header buses reachable  -> dual-bus wiring possible, TCA9548A not needed"
echo "  * exactly 1 header bus       -> TCA9548A required (3x MPU6050 only have 2 addresses)"
echo "  * buses listed but all empty -> they are probably internal (PMIC/display), not the headers"

# Optional: walk a TCA9548A if one is present at 0x70.
# Only on buses classified FREE/INUSE -- never on a BOGUS bus, where 0x70 "answering" means nothing
# and the channel-select writes would go to unrelated hardware.
for dev in $buses; do
  n="${dev##*/i2c-}"
  [ "${BUS_KIND[$n]:-}" = "BOGUS" ] && continue
  if i2cdetect -y -r "$n" 2>/dev/null | grep -q ' 70 '; then
    echo
    echo "== TCA9548A found at 0x70 on bus $n -- walking channels =="
    for ch in 0 1 2; do
      i2cset -y "$n" 0x70 $((1 << ch)) 2>/dev/null
      echo "-- channel $ch (expect one MPU6050 at 0x68) --"
      i2cdetect -y -r "$n" 2>/dev/null | sed -n '2,$p'
    done
    i2cset -y "$n" 0x70 0x00 2>/dev/null   # deselect all channels again
  fi
done
