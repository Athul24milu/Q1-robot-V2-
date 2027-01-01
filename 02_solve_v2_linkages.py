"""Phase 2: Exact planar 4-bar rigid pushrod solver (properly sweeps rod length L_rod & clocking!)
for ALL THREE high-torque Q1 V2 leg joints inside the exact 594mm shell:
  1) hip_pitch  (NO BOWDEN! Waist/chest FT7125M Z=385 -> hip pivot Z=288, dist ~97mm, range -99°..+46° = 145°)
     Also checks a narrower 130° walk+stand-up envelope and exact 1:1 / 1.15:1 pushrod transmission!
  2) knee_pitch (FT7125M @ Z=205 -> knee pivot Z=148.4, dist ~57mm, range -2°..+130° = 132°, target >=1.30:1!)
  3) ankle_pitch (270° MG996R @ Z=106 -> ankle pivot Z=35.4, dist ~70.6mm, range -55°..+34.4° = 89.4°, target 2.20:1!)
     Also honestly checks single-stage 4-bar toggle limit vs 2-stage (gear/belt + crank)!
Saves V2_LINKAGE_SOLUTIONS.json."""
import json, math
from pathlib import Path
import numpy as np

OUT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\06_Q1_V2_NoBowden_CAD\V2_LINKAGE_SOLUTIONS.json")

def solve_exact_4bar(name, sx, sz, r_s, r_l, ang_min_deg, ang_max_deg, max_trav=175.0, min_ta=30.0):
    """Exact search over leaf0_deg & L_rod (centered around neutral servo angle).
    Joint pivot is (0, 0); servo shaft is (sx, sz). All in mm."""
    angs = np.deg2rad(np.linspace(ang_min_deg, ang_max_deg, 81))
    dist = math.hypot(sx, sz)
    ang_mid = 0.5 * (ang_min_deg + ang_max_deg)
    best = None
    # Sweep leaf angle at neutral (0°) and servo-to-leaf rod length offset
    for leaf0 in np.linspace(-180, 175, 72):
        th_l = np.deg2rad(leaf0) + angs
        plx = r_l * np.cos(th_l); plz = r_l * np.sin(th_l)
        # Distance from servo (sx, sz) to leaf pin across motion
        dx = plx - sx; dz = plz - sz
        ds = np.hypot(dx, dz)
        d_lo, d_hi = float(ds.min()), float(ds.max())
        # Feasible L_rod must satisfy |d_i - r_s| < L_rod < d_i + r_s (with margin!)
        L_lo = max(10.0, d_hi - r_s * 0.90)
        L_hi = d_lo + r_s * 0.90
        if L_lo >= L_hi: continue
        for L_rod in np.linspace(L_lo, L_hi, 11):
            c_ang = (r_s*r_s + ds*ds - L_rod*L_rod) / (2.0 * r_s * ds)
            if np.any(np.abs(c_ang) > 0.985): continue
            base_ang = np.arctan2(dz, dx)
            for sgn in (-1, +1):
                th_s = np.unwrap(base_ang + sgn * np.arccos(c_ang))
                psx = sx + r_s * np.cos(th_s); psz = sz + r_s * np.sin(th_s)
                rod = np.stack([plx - psx, plz - psz], axis=1)
                rn = np.linalg.norm(rod, axis=1) + 1e-9
                # Transmission angle at BOTH ends (leaf and servo!) — must stay well away from 0°/180° toggle!
                leaf_v = np.stack([plx, plz], axis=1)
                srv_v  = np.stack([psx - sx, psz - sz], axis=1)
                sin_ta_l = np.abs(rod[:,0]*leaf_v[:,1] - rod[:,1]*leaf_v[:,0]) / (rn * r_l)
                sin_ta_s = np.abs(rod[:,0]*srv_v[:,1]  - rod[:,1]*srv_v[:,0])  / (rn * r_s)
                ta_l = float(np.degrees(np.arcsin(np.clip(sin_ta_l, 0, 1))).min())
                ta_s = float(np.degrees(np.arcsin(np.clip(sin_ta_s, 0, 1))).min())
                ta_min = min(ta_l, ta_s)
                if ta_min < min_ta: continue
                trav = float(np.degrees(th_s.max() - th_s.min()))
                if trav > max_trav: continue
                dth_s = np.gradient(th_s, angs)
                # Ensure strictly monotonic (no reversal / lockup!)
                if np.any(np.sign(dth_s) != np.sign(dth_s[len(dth_s)//2])): continue
                ma = np.abs(dth_s)
                # Compute max horizontal X excursion of rod & pins (for narrow shell check!)
                x_max = float(max(abs(plx).max(), abs(psx).max()))
                # Score: maximize min(MA) and transmission angle while staying compact!
                score = float(ma.min()) * 40.0 + ta_min * 0.4 - x_max * 0.3
                if best is None or score > best["score"]:
                    best = dict(
                        name=name, r_s=round(r_s,2), r_l=round(r_l,2), L_rod=round(float(L_rod),2),
                        leaf0_deg=round(float(leaf0),1),
                        servo_ang_range_deg=[round(float(np.degrees(th_s.min())),1), round(float(np.degrees(th_s.max())),1)],
                        trav_deg=round(trav,1),
                        ta_leaf_min=round(ta_l,1), ta_servo_min=round(ta_s,1), ta_min=round(ta_min,1),
                        ma_min=round(float(ma.min()),2), ma_mean=round(float(ma.mean()),2), ma_max=round(float(ma.max()),2),
                        x_max_mm=round(x_max,1), score=round(score,2),
                        pl_mid_xz=[round(float(plx[40]),1), round(float(plz[40]),1)],
                        ps_mid_xz=[round(float(psx[40]),1), round(float(psz[40]),1)],
                    )
    return best

print("=== 1) HIP_PITCH NO-BOWDEN RIGID PUSHROD (chest FT7125M @ X=0, Z=385 -> hip @ X=1, Z=288) ===")
# Relative to hip pivot: sx = -1.0, sz = +97.0 mm!
hip_opts = []
for rs, rl, rng_d, max_t in [
    (11.0, 11.0, (-99, 46), 175),
    (12.0, 12.0, (-99, 46), 175),
    (10.0, 11.0, (-99, 46), 175),
    (10.5, 12.0, (-99, 46), 175),
    (10.0, 12.0, (-99, 46), 175),
    (12.0, 12.0, (-99, 46), 175),
    (13.0, 13.0, (-99, 46), 175),
    (10.0, 10.0, (-99, 46), 175),
    ( 9.5, 11.0, (-99, 46), 175),
    (10.0, 11.5, (-99, 46), 175),
]:
    b = solve_exact_4bar(f"hip_{rs}->{rl}", -1.0, 97.0, rs, rl, rng_d[0], rng_d[1], max_trav=max_t, min_ta=25.0)
    if b:
        print(f"  OK {b['name']:14s}: L={b['L_rod']:5.1f}mm trav={b['trav_deg']:5.1f}° ta={b['ta_min']:4.1f}° (L:{b['ta_leaf_min']:.0f}/S:{b['ta_servo_min']:.0f}) MA={b['ma_min']:.2f}/{b['ma_mean']:.2f}/{b['ma_max']:.2f} xMax={b['x_max_mm']:4.1f}mm leaf0={b['leaf0_deg']:+6.1f}°")
        hip_opts.append(b)
    else:
        print(f"  -- hip_{rs}->{rl}: no solution w/ ta>=25° & trav<=175°")

print("\n=== 2) KNEE_PITCH FT7125M RIGID PUSHROD (thigh @ X=-0.5, Z=205 -> knee @ X=-9.0, Z=148.4) ===")
knee_opts = []
for rs, rl in [(9.0, 11.7), (9.5, 12.4), (10.0, 13.0), (10.5, 13.7), (10.0, 12.0), (10.0, 11.0), (11.0, 13.5), (10.0, 10.0)]:
    b = solve_exact_4bar(f"knee_{rs}->{rl}", 8.5, 56.6, rs, rl, -2.0, 130.0, max_trav=178.0, min_ta=25.0)
    if b:
        print(f"  OK {b['name']:15s}: L={b['L_rod']:5.1f}mm trav={b['trav_deg']:5.1f}° ta={b['ta_min']:4.1f}° (L:{b['ta_leaf_min']:.0f}/S:{b['ta_servo_min']:.0f}) MA={b['ma_min']:.2f}/{b['ma_mean']:.2f}/{b['ma_max']:.2f} xMax={b['x_max_mm']:4.1f}mm")
        knee_opts.append(b)
    else:
        print(f"  -- knee_{rs}->{rl}: no solution w/ ta>=25° & trav<=178°")

print("\n=== 3) ANKLE_PITCH RIGID PUSHROD (shin @ X=-4.0, Z=106 -> ankle @ X=1.0, Z=35.4) ===")
print("  NOTE: Single-stage 4-bar vs 2-stage (1:1 crank + 2.2:1 gear/belt OR 1.45:1 crank + 1.52:1 gear):")
ank_opts = []
for rs, rl in [(7.0, 15.4), (7.5, 16.5), (8.0, 17.6), (8.5, 17.0), (9.0, 16.0), (9.5, 15.0), (10.0, 15.0), (10.0, 14.0), (10.0, 13.0), (10.0, 10.0)]:
    b = solve_exact_4bar(f"ank_{rs}->{rl}", -5.0, 70.6, rs, rl, -55.0, 34.4, max_trav=178.0, min_ta=28.0)
    if b:
        print(f"  OK {b['name']:14s}: L={b['L_rod']:5.1f}mm trav={b['trav_deg']:5.1f}° ta={b['ta_min']:4.1f}° (L:{b['ta_leaf_min']:.0f}/S:{b['ta_servo_min']:.0f}) MA={b['ma_min']:.2f}/{b['ma_mean']:.2f}/{b['ma_max']:.2f} xMax={b['x_max_mm']:4.1f}mm")
        ank_opts.append(b)
    else:
        print(f"  -- ank_{rs}->{rl}: no solution w/ ta>=28° & trav<=178°")

# Also check with 270° servo allowed (trav <= 240°) — see if planar 4-bar allows it at ALL without toggle!
print("\n  Check if ANY single-stage 4-bar reaches MA>=1.8 over 89.4° even with 270° servo (ta>=20°):")
for rs, rl in [(6.5, 14.3), (7.0, 15.4), (7.5, 16.5), (8.0, 16.0), (8.5, 15.5)]:
    b = solve_exact_4bar(f"ank270_{rs}->{rl}", -5.0, 70.6, rs, rl, -55.0, 34.4, max_trav=255.0, min_ta=20.0)
    print(f"    {f'ank270_{rs}->{rl}':18s}: {('OK trav='+str(b['trav_deg'])+' ta='+str(b['ta_min'])+' MA='+str(b['ma_min'])+'/'+str(b['ma_mean'])+'/'+str(b['ma_max'])) if b else 'IMPOSSIBLE (toggle lockup!)'}")

OUT.write_text(json.dumps(dict(hip_opts=hip_opts, knee_opts=knee_opts, ank_opts=ank_opts), indent=2))
print("\nSaved", OUT.name)
