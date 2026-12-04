#!/usr/bin/env python3
"""Plateau check for a running rsl_rl train log (2026-11-25, operator: "8500 中間沒進步就直接往下一階段").
  t4_plateau.py LOG STAGE_START_IT MIN_ITERS [WIN=500] [GAIN=0.03] [SS_MIN=15]
Prints 'STOP <why>' when ALL hold, else 'GO <why>':
  * iterations since stage start >= MIN_ITERS, and the log holds >= 2*WIN iterations;
  * mean 'Mean reward' over the last WIN iterations is < (1+GAIN) x the WIN before it;
  * the policy steps: single_support_s / episode length >= SS_MIN e-5 over the last WIN
    (the original slow32 teacher sat at ~20 from iteration 250 on; a stander reads ~1-2)."""
import re, sys
log, s0, mn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
win = int(sys.argv[4]) if len(sys.argv) > 4 else 500
gain = float(sys.argv[5]) if len(sys.argv) > 5 else 0.03
ssmin = float(sys.argv[6]) if len(sys.argv) > 6 else 15.0
t = open(log, errors="ignore").read().replace("\x1b[1m", "").replace("\x1b[0m", "")
rows = []
for b in t.split("Learning iteration")[1:]:
    m = re.match(r"\s*(\d+)/", b)
    if not m:
        continue
    g = lambda k: (lambda x: float(x.group(1)) if x else None)(re.search(re.escape(k) + r":\s*([-\d.eE]+)", b))
    R, L, ss = g("Mean reward"), g("Mean episode length"), g("Episode_Reward/single_support_s")
    if None not in (R, L, ss) and L > 0:
        rows.append((int(m.group(1)), R, ss / L * 1e5))
if not rows:
    print("GO no rows"); sys.exit()
it = rows[-1][0]
if it - s0 < mn or len(rows) < 2 * win:
    print(f"GO it {it} (stage +{it - s0}, need {mn}), rows {len(rows)}"); sys.exit()
a = rows[-win:]; b = rows[-2 * win:-win]
ra = sum(r[1] for r in a) / win; rb = sum(r[1] for r in b) / win; ss = sum(r[2] for r in a) / win
why = f"it {it} reward {rb:.1f}->{ra:.1f} ({(ra / rb - 1) * 100 if rb else 0:+.1f}%) ss/len {ss:.1f}"
print(("STOP " if (rb > 0 and ra < rb * (1 + gain) and ss >= ssmin) else "GO ") + why)
