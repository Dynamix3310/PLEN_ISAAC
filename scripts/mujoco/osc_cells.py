#!/usr/bin/env python3
"""Summarise sim2sim SIM2SIM_TRACE files per cell: life, |dcmd| deg/step, 5-9 Hz share, peak Hz (vs the robot 2026-11-27)."""
import numpy as np, sys, glob, collections, json
real_names=['lb_servo_l_hip','rb_servo_r_hip','l_hip_l_thigh','r_hip_r_thigh','l_thigh_l_knee','r_thigh_r_knee','l_knee_l_shin','r_knee_r_shin','l_shin_l_ankle','r_shin_r_ankle','l_ankle_l_foot','r_ankle_r_foot']
agg=collections.defaultdict(list)
for p in sorted(glob.glob(sys.argv[1]+"/*.npz")):
    z=np.load(p); T=z["trace"]; ctrl=list(z["ctrl"]); idx=[ctrl.index(n) for n in real_names]
    tt=T[:,0]; C=T[:,1:17][:,idx]; m=tt>=0.3
    key=p.split('/')[-1].rsplit('_',2)[0]
    if m.sum()<60: agg[key].append((tt[-1],np.nan,np.nan,np.nan)); continue
    C=C[m]; dC=np.diff(C,axis=0)
    x=C-np.array([np.convolve(C[:,j],np.ones(21)/21,'same') for j in range(12)]).T
    f=np.fft.rfftfreq(len(x),0.01); F=(np.abs(np.fft.rfft(x*np.hanning(len(x))[:,None],axis=0))**2).sum(1); mm=f>0.3
    agg[key].append((tt[-1], np.degrees(np.abs(dC).mean()), F[(f>=5)&(f<9)].sum()/F[mm].sum(), f[mm][np.argmax(F[mm])]))
print(f"{'cell':22s} lives  life_med  |dcmd|  5-9Hz  peak_Hz")
for k in sorted(agg):
    v=np.array(agg[k]); print(f"{k:22s} {len(v):4d}  {np.median(v[:,0]):7.1f}s  {np.nanmean(v[:,1]):5.2f}  {np.nanmean(v[:,2]):5.2f}  {np.nanmedian(v[:,3]):5.2f}")
print("REAL (3 runs)             -         -     1.57-1.83  0.68-0.78  5.9-7.0")
