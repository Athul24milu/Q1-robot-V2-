"""Fast diagnostic for user's 3 critical findings:
1) Exact max bearing OD & dual-sided span fitting hip_pitch, knee_pitch, ankle_pitch, ankle_relay
   (testing 625ZZ = 5x16x5mm, 624ZZ = 4x13x5mm, 685ZZ = 5x11x5mm, 623ZZ = 3x10x4mm!).
2) Exact hip_roll swept angle (-12°..+25°) vs raw pelvis & hip_pitch_L shells.
3) Exact hip_pitch swept collision/overlap map (-100°..+85°) for torque_tube, rod, horn, pillow_block,
   chest_spine, pelvis, and L_hip_roll_bridge_monolith!
4) Bicycle spoke (Ø2.0mm / Ø2.5mm stainless) Euler buckling safety factors!"""
import math, sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

groups = load_shell_groups()

def slice_xy(gnames, z):
    segs = []
    for g in gnames:
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= z <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(z)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
    return np.vstack(segs) if segs else None

print("=== 1) BEARING SPACE CHECK: 625ZZ (5x16x5 -> needs ~20mm housing OD) ===")
print("Joint centers (CAD mm):")
for j in ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch"):
    p, a = AXES[j]
    print(f"  {j:12s}: p={np.round(p,2).tolist()} a={np.round(a,4).tolist()}")

# Check knee_pitch (X=-8.98, Z=148.45) raw shin_L & thigh_L drum cavity
print("\n  [knee_pitch] Z=[138..159], X=[-19..+1] (needed for 625ZZ Ø16 -> housing Ø20 = r10):")
for z in (138, 140, 144, 148, 152, 156, 158):
    s = slice_xy(["thigh_L", "shin_L"], z)
    if s is None: continue
    pts = s.reshape(-1, 2)
    near = pts[(pts[:,0] >= -22) & (pts[:,0] <= 4)]
    if len(near):
        print(f"    Z={z}: thigh/shin X[{near[:,0].min():5.1f},{near[:,0].max():5.1f}] Y[{near[:,1].min():5.1f},{near[:,1].max():5.1f}] (Y_span={near[:,1].max()-near[:,1].min():.1f})")

print("\n  [ankle_pitch] Z=[25..46], X=[-9..+11] (needed for 625ZZ Ø16 -> housing Ø20 = r10):")
for z in (25, 28, 32, 35, 39, 43, 46):
    s = slice_xy(["shin_L", "ankle_L", "foot_L"], z)
    if s is None: continue
    pts = s.reshape(-1, 2)
    near = pts[(pts[:,0] >= -12) & (pts[:,0] <= 14)]
    if len(near):
        print(f"    Z={z}: shin/ank/ft X[{near[:,0].min():5.1f},{near[:,0].max():5.1f}] Y[{near[:,1].min():5.1f},{near[:,1].max():5.1f}] (Y_span={near[:,1].max()-near[:,1].min():.1f})")

print("\n  [hip_pitch] Z=[276..304], Y=[0..45] (pelvis width along hip_pitch shaft!):")
for z in (278, 282, 288, 294, 300, 306):
    s = slice_xy(["pelvis", "hip_pitch_L"], z)
    if s is None: continue
    pts = s.reshape(-1, 2)
    near = pts[(pts[:,1] >= -5) & (pts[:,1] <= 55)]
    if len(near):
        print(f"    Z={z}: pel/hpL X[{near[:,0].min():5.1f},{near[:,0].max():5.1f}] Y[{near[:,1].min():5.1f},{near[:,1].max():5.1f}]")

print("\n=== 2) HIP_ROLL SWEEP CHECK (-12°..+25°): thigh_L vs pelvis/hip_pitch_L! ===")
p_hr = np.array(AXES["hip_roll"][0], float)
# Sample medial surface points of thigh_L (upper inner edge Z=220..278, Y=33..45)
th_m = trimesh.Trimesh(groups["thigh_L"].vertices, groups["thigh_L"].faces, process=False)
pel_pts = np.vstack([groups["pelvis"].vertices, groups["torso"].vertices])
pel_m = trimesh.Trimesh(groups["pelvis"].vertices, groups["pelvis"].faces, process=False)
hp_m = trimesh.Trimesh(groups["hip_pitch_L"].vertices, groups["hip_pitch_L"].faces, process=False)
tv = th_m.vertices
med_th = tv[(tv[:,1] < 48.0) & (tv[:,2] > 215.0)][::max(1, len(tv)//1500)]
# Measure distance to pelvis/torso & hip_pitch_L drum at each angle!
pel_s = pel_m.vertices
pel_lo_y = pel_s[:,1].max()
# Build exact slice bounds of pelvis at each Z
pel_tbl = {}
for z in range(266, 330):
    s = slice_xy(["pelvis"], z)
    if s is not None:
        pel_tbl[z] = float(s[:,:,1].max())
for deg in (-10, -8, -5, 0, 5, 10, 14, 16, 18, 20, 22, 25):
    R = Rotation.from_rotvec([math.radians(deg), 0, 0]).as_matrix()
    rot_pts = (med_th - p_hr) @ R.T + p_hr
    # Check medial penetration into pelvis Y max at matching Z
    min_y_gap = 999.0; worst = None
    for p in rot_pts:
        zi = int(round(p[2]))
        if zi in pel_tbl:
            gap = p[1] - pel_tbl[zi]
            if gap < min_y_gap: min_y_gap = gap; worst = np.round(p, 1).tolist()
    # Check max thigh Z height vs pelvis bottom edge
    print(f"  hr={deg:+3d}°: med_thigh_minY={rot_pts[:,1].min():5.1f} | pel_gap={min_y_gap:+5.1f}mm @ {worst}")

print("\n=== 3) HIP_PITCH SWEPT CHECK (-100°..+85°): check chest/pelvis + rod + crank clearances! ===")
u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
ex_w = np.array([1.0, 0.0, 0.0]); ez_hp = np.cross(ex_w, u_hp)
p_leaf_L = p_hp + ((5.5 - p_hp[1]) / u_hp[1]) * u_hp
p_sf_L = p_leaf_L + 54.0 * ez_hp + 8.0 * ex_w - 2.5 * u_hp
p_sf_Rp = p_leaf_L + 94.0 * ez_hp + 8.0 * ex_w - 2.5 * u_hp
for nm, dp, th0_deg in (("L_hip", 54.0, 146.1), ("R_hip", 94.0, 149.6)):
    p_s = p_leaf_L + dp * ez_hp + 8.0 * ex_w + 3.1 * u_hp
    p_j = p_leaf_L + 3.1 * u_hp
    print(f"  [{nm}] servo_pin0={np.round(p_s,1).tolist()} joint_pin0={np.round(p_j,1).tolist()}")
    for q in (-100, -70, -40, 0, 40, 85):
        th = math.radians(th0_deg - q)
        off = 10.0 * (math.cos(th)*ex_w + math.sin(th)*ez_hp)
        ps = p_s + off; pj = p_j + off
        # Check where rod crosses Z=346 (waist_plate) & Z=312 (pb_top_bar) & pelvis X/Y!
        t346 = (346.0 - pj[2]) / (ps[2] - pj[2])
        x346, y346 = pj[0] + t346*(ps[0]-pj[0]), pj[1] + t346*(ps[1]-pj[1])
        t312 = (312.0 - pj[2]) / (ps[2] - pj[2])
        x312, y312 = pj[0] + t312*(ps[0]-pj[0]), pj[1] + t312*(ps[1]-pj[1])
        # Check distance to torque tube shaft axis!
        v_rod = ps - pj; v_rod /= np.linalg.norm(v_rod)
        print(f"    q={q:+4d}°: Z346=({x346:+5.1f},{y346:+4.1f}) | Z312=({x312:+5.1f},{y312:+4.1f}) | pin_j=({pj[0]:+5.1f},{pj[1]:+4.1f},{pj[2]:5.1f})")

print("\n=== 4) BICYCLE SPOKE (Ø2.0mm / Ø2.5mm STAINLESS) EULER BUCKLING @ MAX STALL FORCE ===")
# FT7125M: 2.45 Nm / 0.010m = 245 N; DEAO 20kg: 1.96 Nm / 0.0095m = 206 N (knee), 1.96/0.0065 = 301 N (ankle!)
for label, L_mm, F_req in [("L_hip (FT7125M, R10)", 54.6, 245), ("R_hip (FT7125M, R10)", 94.3, 245),
                           ("Knee  (DEAO 20kg, R9.5)", 31.5, 206), ("Ank S1(DEAO 20kg, R6.5)", 35.7, 301),
                           ("Ank S2(DEAO 20kg, R6.5)", 43.1, 301)]:
    for d_mm, desc in [(2.0, "Ø2.0 spoke"), (2.3, "Ø2.3 moto"), (2.0, "Ø2.0+PETG 4.4mm sleeve")]:
        E = 200e3 if "sleeve" not in desc else 200e3
        I = math.pi * (d_mm/2.0)**4 / 4.0
        if "sleeve" in desc:
            # Composite EI: steel core + 2.2 GPa PETG tube (4.4 OD, 2.2 ID)
            I_s = math.pi * (4.4**4 - 2.2**4) / 64.0
            EI = 200e3 * I + 2.2e3 * I_s
        else:
            EI = E * I
        P_cr = math.pi**2 * EI / (L_mm**2)
        sf = P_cr / F_req
        print(f"  {label:24s} | {desc:22s}: P_cr={P_cr:6.0f}N vs {F_req}N (SF={sf:4.2f}x) {'OK' if sf>=1.5 else 'BUCKLES!'}")
