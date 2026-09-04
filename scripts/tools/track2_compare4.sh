#!/usr/bin/env bash
# Four-way transport-delay dose-response, binned by dv (never by iteration).
#   A = 100 % transport (26-42 ms)   B = 50 % (13-21)   C = 0 %   D = 25 % (6.5-10.5, run E)
O=/home/dynamix/.claude/jobs/648e308e/tmp
N=/home/dynamix/.claude/jobs/2e9c4c5a/tmp
M=$O/matched_dv.sh
bin() { bash "$M" "$1" 2>/dev/null | awk '{b=int($1/0.02+0.5)*0.02; n[b]++; s[b]+=$2; c[b]+=$3}
        END {for (b in n) printf "%.2f %.1f %.1f\n", b, s[b]/n[b], c[b]/n[b]}' | sort -n; }
bin "$O/train_v2.log"  > /tmp/_A.$$
bin "$O/train_v4.log"  > /tmp/_B.$$
bin "$N/train_E.log"   > /tmp/_D.$$
bin "$O/train_v3.log"  > /tmp/_C.$$
echo "       | 34ms (100%)     | 17ms (50%)      | 8.5ms (25%)     | 0ms"
echo "    dv |  surv%    cp_mm |  surv%    cp_mm |  surv%    cp_mm |  surv%    cp_mm"
echo "-------+-----------------+-----------------+-----------------+----------------"
cat /tmp/_A.$$ /tmp/_B.$$ /tmp/_D.$$ /tmp/_C.$$ | awk '{print $1}' | sort -n -u | while read -r d; do
  a=$(awk -v d="$d" '$1==d {printf "%6.1f   %6.1f", $2,$3}' /tmp/_A.$$)
  b=$(awk -v d="$d" '$1==d {printf "%6.1f   %6.1f", $2,$3}' /tmp/_B.$$)
  e=$(awk -v d="$d" '$1==d {printf "%6.1f   %6.1f", $2,$3}' /tmp/_D.$$)
  c=$(awk -v d="$d" '$1==d {printf "%6.1f   %6.1f", $2,$3}' /tmp/_C.$$)
  printf "%6s | %-15s | %-15s | %-15s | %-15s\n" "$d" "${a:-    --       --}" "${b:-    --       --}" "${e:-    --       --}" "${c:-    --       --}"
done
rm -f /tmp/_A.$$ /tmp/_B.$$ /tmp/_C.$$ /tmp/_D.$$
