#!/usr/bin/env python3
"""shake_search companion (2026-11-29).
  pick  <cells.txt> <out_cellfile> [--max N]   cells where the reference bundle shakes like the robot
                                               (|dcmd| >= 1.2 deg/step, 5-9 Hz share >= 0.55, peak 5-8 Hz)
  score <cells.txt> [<cells.txt> ...]          per candidate: share of cells survived (no fall in 2 seeds),
                                               mean |dcmd|, mean 5-9 Hz share, how many cells shake
"""
import re, sys
PAT = re.compile(r"s([\d.]+)_p([\d.]+)_f([\d.]+)_j([\d.]+)_t([\d.]+)_n([\d.]+)-([\d.]+)_r(\S+?)_d(\d+)$")

def rows(path):
    out = []
    for ln in open(path):
        f = ln.split()
        if len(f) != 6 or not PAT.match(f[0]):
            continue
        try:
            out.append((f[0], int(f[1]), float(f[2].rstrip('s')), float(f[3]), float(f[4]), float(f[5])))
        except ValueError:
            pass
    return out

def shakes(r):
    return r[3] == r[3] and r[3] >= 1.2 and r[4] >= 0.55 and 5.0 <= r[5] <= 8.0

if sys.argv[1] == "pick":
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 10 ** 9
    R = [r for r in rows(sys.argv[2]) if shakes(r)]
    # rank by closeness to the robot (1.7 deg/step, 0.73, 6.5 Hz)
    R.sort(key=lambda r: abs(r[3] - 1.7) / 1.7 + abs(r[4] - 0.73) / 0.73 + abs(r[5] - 6.5) / 6.5)
    with open(sys.argv[3], "w") as fo:
        for r in R[:mx]:
            m = PAT.match(r[0]); st, pb, fr, jf, ts, an, gn, sr, dl = m.groups()
            fo.write(f"{st} {pb} {dl} {fr} {jf} {ts} {an} {gn} {sr}\n")
    print(f"{len(R)} shaking cells (wrote {min(len(R), mx)})")
    for r in R[:mx]:
        print(f"  {r[0]:58s} |dcmd| {r[3]:.2f}  5-9Hz {r[4]:.2f}  {r[5]:.2f} Hz")
else:
    print(f"{'candidate':34s} cells  survive  shake  |dcmd|  5-9Hz")
    for p in sys.argv[2:]:
        R = rows(p)
        if not R:
            print(f"{p:34s} no rows"); continue
        surv = sum(1 for r in R if r[1] <= 2 and r[2] >= 13.0) / len(R)   # 2 seeds, no restart, full 13.5 s
        sh = sum(1 for r in R if shakes(r))
        dc = [r[3] for r in R if r[3] == r[3]]; hz = [r[4] for r in R if r[4] == r[4]]
        name = p.split('/')[-2]
        print(f"{name:34s} {len(R):5d}  {surv:6.0%}  {sh:5d}  {sum(dc)/max(1,len(dc)):5.2f}  {sum(hz)/max(1,len(hz)):5.2f}")
