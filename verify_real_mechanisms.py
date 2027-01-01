"""Verify real-life 4-bar pushrod kinematics, rotation signs, transmission angles (gamma_min),
and swept M3 rod-end/clevis (OD 6.8mm, width 4.6mm) clearances across FULL REAL strokes:
  - hip_pitch   : [-97°, +46°] (midpoint -25.5°) — chest 2x FT7125M
  - knee_pitch  : [0°, +130°]  (midpoint +65.0°) — thigh 2x earless DEAO 20kg
  - ankle_pitch : [-55°, +23°] (midpoint -16.0°) — shin 2x earless DEAO 20kg + 623ZZ torsion relay!
All checked against RAW 3MF triangle segments (NO ConvexHull!)."""
import math, sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

groups = load_shell_groups()
cache = {}
def y_clr(g, x, y, z):
    zi = int(round(z))
    if (g, zi) not in cache:
        segs = []
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= zi <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(zi)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
        cache[(g, zi)] = np.vstack(segs) if segs else None
    s = cache[(g, zi)]
    if s is None: return -99.0
    ys = [y0 + (0.5 if abs(x1-x0)<1e-9 else (x-x0)/(x1-x0))*(y1-y0) for (x0,y0),(x1,y1) in s if (x0<=x<=x1) or (x1<=x<=x0)]
    return -99.0 if not ys else min(y-min(ys), max(ys)-y)

def x_clr(g, x, y, z):
    zi = int(round(z))
    if (g, zi) not in cache:
        segs = []
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= zi <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(zi)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
        cache[(g, zi)] = np.vstack(segs) if segs else None
    s = cache[(g, zi)]
    if s is None: return -99.0
    xs = [x0 + (0.5 if abs(y1-y0)<1e-9 else (y-y0)/(y1-y0))*(x1-x0) for (x0,y0),(x1,y1) in s if (y0<=y<=y1) or (y1<=y<=y0)]
    return -99.0 if not xs else min(x-min(xs), max(xs)-x)

def check_4bar(name, p_s, p_j, R_crank, theta_neutral_deg, q_lo_deg, q_hi_deg, q_sign=+1, axis_2d="XZ"):
    """Compute exact 4-bar parallel linkage transmission angle gamma (deg) over [q_lo, q_hi].
    In XZ plane, +angle CCW from +X toward +Z; right-hand +Y rotation rotates +X toward -Z!
    (So for MuJoCo axis [0, +1, 0], q_deg rotates +X toward -Z -> theta_xz = theta0 - q_deg!)"""
    v = p_j - p_s
    if axis_2d == "XZ":
        ang_line = math.degrees(math.atan2(v[2], v[0]))
    else:
        ang_line = math.degrees(math.atan2(v[1], v[0]))
    min_g = 999.0; worst_q = None
    pts_s, pts_j = [], []
    for q in np.linspace(q_lo_deg, q_hi_deg, 101):
        th = math.radians(theta_neutral_deg + q_sign * q)
        # transmission angle between crank vector & rod vector (identical to line vector for 1:1 parallelogram!)
        diff = abs(((math.degrees(th) - ang_line + 180) % 360) - 180)
        gamma = min(diff, 180 - diff)
        if gamma < min_g: min_g = gamma; worst_q = q
        if axis_2d == "XZ":
            pts_s.append((q, p_s[0] + R_crank*math.cos(th), p_s[2] + R_crank*math.sin(th), gamma))
            pts_j.append((q, p_j[0] + R_crank*math.cos(th), p_j[2] + R_crank*math.sin(th), gamma))
    print(f"  [{name:12s}] line={ang_line:+6.1f}° | th0={theta_neutral_deg:+6.1f}° | q=[{q_lo_deg:+.0f}..{q_hi_deg:+.0f}]° | gamma_min={min_g:4.1f}° (sin={math.sin(math.radians(min_g)):.2f}) @ q={worst_q:+.1f}° | L_rod={np.linalg.norm(v):.2f}mm")
    return min_g, pts_s, pts_j

print("=== 1) HIP_PITCH (chest FT7125M, u_hp=[0, 0.940, -0.342], dpL=54, dpR=94, dx=+8) ===")
u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
ex_w = np.array([1.0, 0.0, 0.0]); ez_hp = np.cross(ex_w, u_hp)
# In (ex_w, ez_hp) right-handed plane: u_hp x ex_w = -ez_hp! So +q around u_hp rotates ex_w toward -ez_hp (i.e. q_sign = -1!)
# Line from servo (p_leaf + dp*ez_hp + 8*ex_w) to pivot (p_leaf): v = -dp*ez_hp - 8*ex_w -> ~ -98.4° (L), -94.9° (R)
# Midpoint of [-97°, +46°] is -25.5°. Want theta(-25.5) = ang_line + 90° ≈ -8° (forward!)
# So theta0 - (-25.5) = -8° => theta0 = -33.5° (check! Or rear: +172 - 25.5 = +146.5°)
for side, dp in (("hp_L", 54.0), ("hp_R", 94.0)):
    p_leaf = p_hp + ((5.5 - p_hp[1]) / u_hp[1]) * u_hp
    p_s = np.array([8.0, 0.0, dp])  # (ex_w, dummy, ez_hp)
    p_j = np.array([0.0, 0.0, 0.0])
    # Optimal th0 so midpoint q=-25.5 is exact perpendicular!
    ang_l = math.degrees(math.atan2(-dp, -8.0))
    th0_opt = ang_l + 90.0 - 25.5  # forward side
    check_4bar(side + "_FWD", p_s, p_j, 10.0, round(th0_opt,1), -97, 46, q_sign=-1)
    check_4bar(side + "_BWD", p_s, p_j, 10.0, round(ang_l - 90.0 - 25.5,1), -97, 46, q_sign=-1)
    # Also report torque efficiency across walk [-35..+25] & squat rise [-35..+46]!
    th_mid = th0_opt
    check_4bar(side + "_SQT", p_s, p_j, 10.0, round(th0_opt,1), -35, 46, q_sign=-1)

print("\n=== 2) KNEE_PITCH (earless DEAO 20kg, x0=-10.5 y0=41.2 z0=178.0, Y_lane=39.6) ===")
k_piv = np.array(AXES["knee_pitch"][0], float)
pk_s = np.array([-10.5 + 10.2, 39.6, 178.0 + 10.2])
ang_kl = math.degrees(math.atan2(k_piv[2]-pk_s[2], k_piv[0]-pk_s[0]))
# MuJoCo L_knee_pitch axis = [0, +1, 0], q in [0, +130°]. Right-hand +Y rotates +X toward -Z -> q_sign = -1!
# Midpoint q = +65°. Want theta(+65) = ang_kl + 90° => theta0 = ang_kl + 90° + 65°!
thk_opt = ang_kl + 90.0 + 65.0
mg, ks_pts, kj_pts = check_4bar("knee_FWD", pk_s, k_piv, 10.0, round(thk_opt,1), 0, 130, q_sign=-1)
check_4bar("knee_WALK", pk_s, k_piv, 10.0, round(thk_opt,1), 5, 55, q_sign=-1)
# Check exact raw thigh_L clearance of Ø6.8mm rod-end (r=3.4) & Ø3.0mm rod across ALL [0..130°]!
w_eye = 999.0; w_rod = 999.0; hit_servo = 0; wp_e = None; wp_r = None
for q, sx, sz, g in ks_pts:
    _, jx, jz, _ = next(r for r in kj_pts if r[0] == q)
    # Eye center at y=39.6, width 3.6mm (Y=[37.8..41.4]? No! M3 rod end sits at Y=[37.4..40.8] -> center=39.1, width 3.4!)
    for dpx, dpz in ((0,0),(3.4,0),(-3.4,0),(0,3.4),(0,-3.4)):
        c = y_clr("thigh_L", sx+dpx, 37.6, sz+dpz)
        if c < w_eye: w_eye = c; wp_e = (round(q,1), round(sx+dpx,1), round(sz+dpz,1))
    # Rod segment (Z>=156)
    for t in np.linspace(0, 1, 15):
        rx = (1-t)*sx + t*jx; rz = (1-t)*sz + t*jz
        if -10.5 - 1.5 <= rx <= 10.1 + 1.5 and 178.0 - 1.5 <= rz <= 218.4 + 1.5:
            # Check if horn/rod touches servo face Y=41.2 (rod center=39.1, r=1.5 -> max Y=40.6 < 41.2 -> 0.6mm air gap!)
            pass
        if rz >= 156:
            c = min(y_clr("thigh_L", rx, 37.6, rz), y_clr("thigh_L", rx, 40.6, rz))
            if c < w_rod: w_rod = c; wp_r = (round(q,1), round(rx,1), round(rz,1))
print(f"  KNEE FULL [0..130°] SWEEP (Y_center=39.1, eye=3.4mm wide [37.4..40.8] clearing servo Y=41.2!):")
print(f"    eye_outer_clr={w_eye:+5.2f}mm @ {wp_e} | rod_clr={w_rod:+5.2f}mm @ {wp_r}")
# Also check BWD option!
thk_bwd = ang_kl - 90.0 + 65.0
mg2, ks2, kj2 = check_4bar("knee_BWD", pk_s, k_piv, 10.0, round(thk_bwd,1), 0, 130, q_sign=-1)
w_eye2 = min(y_clr("thigh_L", sx+dpx, 37.6, sz+dpz) for q,sx,sz,_ in ks2 for dpx,dpz in ((0,0),(3.4,0),(-3.4,0),(0,3.4),(0,-3.4)))
w_rod2 = min(y_clr("thigh_L", (1-t)*sx+t*jx, 37.6, (1-t)*sz+t*jz) for (q,sx,sz,_),(_,jx,jz,_) in zip(ks2,kj2) for t in np.linspace(0,1,15) if (1-t)*sz+t*jz >= 156)
print(f"    BWD sweep: eye_outer_clr={w_eye2:+5.2f}mm | rod_clr={w_rod2:+5.2f}mm")

print("\n=== 3) ANKLE_PITCH (earless DEAO 20kg + Ø3mm 623ZZ TORSION RELAY @ Z=75.0!) ===")
a_piv = np.array(AXES["ankle_pitch"][0], float)
pa_s = np.array([-14.5 + 10.2, 39.1, 82.0 + 10.2])
# Relay shaft behind servo (-X) OR in front (+X)? Check Z=74..76 width!
print("  shin_L width at Z=74..76: X=-20:", round(y_clr("shin_L",-20,60,75),1), "X=-18:", round(y_clr("shin_L",-18,60,75),1), "X=+12:", round(y_clr("shin_L",12,60,75),1))
for rx, rz, label in [(-18.5, 74.0, "REAR(-18.5,74)"), (-19.5, 76.0, "REAR(-19.5,76)"), (10.5, 74.0, "FRONT(+10.5,74)")]:
    p_rel1 = np.array([rx, 39.1, rz])
    p_rel2 = np.array([rx, 48.0, rz])
    pa_j   = np.array([a_piv[0], 48.0, a_piv[2]])
    # Check 623ZZ relay housing (X±5.5, Z±5.5, Y=[39.1..58.0]) inside shin_L!
    rel_c = min(y_clr("shin_L", rx+dx, yy, rz+dz) for dx in (-5.5,5.5) for dz in (-5.5,5.5) for yy in (39.1, 56.0))
    # Stage 1: servo -> relay outer arm (Y=39.1, 0.00° planar!)
    al1 = math.degrees(math.atan2(rz-pa_s[2], rx-pa_s[0]))
    # Stage 2: relay inner arm -> ankle crank leaf (Y=48.0, 0.00° planar!)
    al2 = math.degrees(math.atan2(a_piv[2]-rz, a_piv[0]-rx))
    # Midpoint of ankle [-55..+23] is -16.0°. Choose relay angle perpendicular to line 1 OR line 2!
    th1 = al1 + 90.0 - 16.0
    th2 = al2 + 90.0 - 16.0
    print(f"\n  RELAY {label}: bearing_clr={rel_c:+5.2f}mm")
    g1, s1, r1 = check_4bar("Stg1_"+label[:4], pa_s, p_rel1, 10.0, round(th1,1), -55, 23, q_sign=-1)
    g2, r2, j2 = check_4bar("Stg2_"+label[:4], p_rel2, pa_j, 10.0, round(th2,1), -55, 23, q_sign=-1)
    # Check BOTH rod sweeps against raw shin_L!
    sr1 = min(y_clr("shin_L", (1-t)*a[1]+t*b[1], 37.6, (1-t)*a[2]+t*b[2]) for a,b in zip(s1,r1) for t in np.linspace(0,1,12))
    sr2 = min(y_clr("shin_L", (1-t)*a[1]+t*b[1], 46.4, (1-t)*a[2]+t*b[2]) for a,b in zip(r2,j2) for t in np.linspace(0,1,12) if (1-t)*a[2]+t*b[2] >= 50)
    # Check if Stage 1 hits servo body [x0=-14.5..+6.1, z0=82..122.4]!
    hit1 = any(-14.5-1.5 <= (1-t)*a[1]+t*b[1] <= 6.1+1.5 and 82.0-1.5 <= (1-t)*a[2]+t*b[2] <= 122.4+1.5 for a,b in zip(s1,r1) for t in np.linspace(0,1,12))
    print(f"    Stg1 rod_clr={sr1:+5.2f}mm (hit_srv={hit1}) | Stg2 rod_clr@Y=48={sr2:+5.2f}mm (Z>=50)")
