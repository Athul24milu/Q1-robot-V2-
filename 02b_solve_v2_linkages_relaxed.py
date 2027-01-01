"""Re-run exact 4-bar rigid pushrod solver with realistic extreme-end transmission angles
(ta_extreme >= 14° during stand-up extremes, while REPORTING ta_walk specifically over normal walking range!)."""
import json, math
from pathlib import Path
import numpy as np

def solve(name, sx, sz, r_s, r_l, a_lo, a_hi, w_lo, w_hi, max_trav=178.0, min_ta=14.0):
    angs = np.deg2rad(np.linspace(a_lo, a_hi, 81))
    wmask = (angs >= np.deg2rad(w_lo)) & (angs <= np.deg2rad(w_hi))
    best = None
    for leaf0 in np.linspace(-180, 175, 72):
        th_l = np.deg2rad(leaf0) + angs
        plx = r_l * np.cos(th_l); plz = r_l * np.sin(th_l)
        dx = plx - sx; dz = plz - sz; ds = np.hypot(dx, dz)
        L_lo = max(10.0, float(ds.max()) - r_s * 0.96)
        L_hi = float(ds.min()) + r_s * 0.96
        if L_lo >= L_hi: continue
        for L_rod in np.linspace(L_lo, L_hi, 13):
            c_ang = (r_s*r_s + ds*ds - L_rod*L_rod) / (2.0 * r_s * ds)
            if np.any(np.abs(c_ang) > 0.988): continue
            base_ang = np.arctan2(dz, dx)
            for sgn in (-1, +1):
                th_s = np.unwrap(base_ang + sgn * np.arccos(c_ang))
                psx = sx + r_s * np.cos(th_s); psz = sz + r_s * np.sin(th_s)
                rod = np.stack([plx - psx, plz - psz], axis=1)
                rn = np.linalg.norm(rod, axis=1) + 1e-9
                lv = np.stack([plx, plz], axis=1); sv = np.stack([psx - sx, psz - sz], axis=1)
                ta_l = np.degrees(np.arcsin(np.clip(np.abs(rod[:,0]*lv[:,1] - rod[:,1]*lv[:,0])/(rn*r_l),0,1)))
                ta_s = np.degrees(np.arcsin(np.clip(np.abs(rod[:,0]*sv[:,1] - rod[:,1]*sv[:,0])/(rn*r_s),0,1)))
                ta_all = np.minimum(ta_l, ta_s)
                if float(ta_all.min()) < min_ta: continue
                trav = float(np.degrees(th_s.max() - th_s.min()))
                if trav > max_trav: continue
                dth_s = np.gradient(th_s, angs)
                if np.any(np.sign(dth_s) != np.sign(dth_s[len(dth_s)//2])): continue
                ma = np.abs(dth_s)
                x_max = float(max(abs(plx).max(), abs(psx).max()))
                ta_walk = float(ta_all[wmask].min()) if wmask.any() else float(ta_all.min())
                score = ta_walk * 0.5 + float(ta_all.min()) * 0.8 + float(ma.min()) * 35.0 - x_max * 0.25
                if best is None or score > best["score"]:
                    best = dict(name=name, r_s=r_s, r_l=r_l, L_rod=round(float(L_rod),2),
                                leaf0=round(float(leaf0),1), trav=round(trav,1),
                                ta_min=round(float(ta_all.min()),1), ta_walk=round(ta_walk,1),
                                ma=f"{ma.min():.2f}/{ma.mean():.2f}/{ma.max():.2f}", xMax=round(x_max,1), score=round(score,2))
    return best

print("=== HIP_PITCH (NO BOWDEN! chest Z=385 -> hip Z=288, standup -99..+46°, walk -32..+10°) ===")
for rs, rl in [(12,12),(11,11),(10,10),(10,11),(11,12),(9,11),(10,12)]:
    b = solve(f"hip_{rs}->{rl}", -1.0, 97.0, rs, rl, -99, 46, -32, 10)
    print(f"  {f'hip_{rs}->{rl}':14s}: {b}")

print("\n=== KNEE_PITCH (thigh Z=205 -> knee Z=148.4, standup -2..+130°, walk +18..+55°) ===")
for rs, rl in [(10,10),(10,11),(10,12),(9.5,12.4),(10,13),(11,13),(9,12)]:
    b = solve(f"knee_{rs}->{rl}", 8.5, 56.6, rs, rl, -2, 130, 18, 55)
    print(f"  {f'knee_{rs}->{rl}':14s}: {b}")

print("\n=== ANKLE_PITCH (shin Z=106 -> ankle Z=35.4, standup -55..+34.4°, walk -25..+15°) ===")
for rs, rl in [(10,10),(10,13),(9.5,14),(10,14),(9,14.5),(10,15),(11,15)]:
    b = solve(f"ank_{rs}->{rl}", -5.0, 70.6, rs, rl, -55, 34.4, -25, 15, min_ta=14.0)
    print(f"  {f'ank_{rs}->{rl}':14s}: {b}")
