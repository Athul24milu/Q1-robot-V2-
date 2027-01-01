"""Fast exact geometry math check before updating build_v2_detailed_cad.py:
1) Compare hip_pitch dual-sided 625ZZ Option A (true straddle Y_crank=13.0, Y_in=5.5, Y_out=20.5)
   vs Option B (Y_crank=5.5, twin outboard Y_in=12.5, Y_out=21.0) against raw torso/pelvis & swept rods!
2) Check exact PCA9685 / UBEC / pelvis / elbow clearances for FT7125M in Option A vs Option B.
3) Check ankle_pitch & knee_pitch 625ZZ dual-sided clearance vs raw skin + Z-bend bicycle spokes!
4) Check exact hip_roll safe limit vs pelvis/hip_pitch_L/thigh_L AND Walk/Fall envelope!"""
import json, math, sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

groups = load_shell_groups()
def slice_pts(gnames, z):
    segs = []
    for g in gnames:
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= z <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(z)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
    return np.vstack(segs).reshape(-1, 2) if segs else None

u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
ex_w = np.array([1.0, 0.0, 0.0])
ez_hp = np.cross(ex_w, u_hp)
ew_hp = np.cross(u_hp, ex_w); ew_hp /= np.linalg.norm(ew_hp)
R_hp = np.column_stack([ex_w, ew_hp, u_hp])

print("=== 1) HIP_PITCH DUAL-SIDED 625ZZ OPTIONS: SERVO ENVELOPES & TORSO MARGIN ===")
corners = np.array([[x, y, z] for x in (-32.2, 12.2) for y in (-12.3, 12.3) for z in (-41.2, -1.0)])
for label, yl, dpL, dpR, dx in [
    ("OptA_straddle_Y13 (Y_in=5.5, Y_out=20.5)", 13.0, 54.0, 94.0, 8.0),
    ("OptA2_straddle_Y13_dx2 (dp=52,92)", 13.0, 52.0, 92.0, 2.0),
    ("OptB_outboard_Y5.5 (Y_in=12.5, Y_out=21.0)", 5.5, 54.0, 94.0, 8.0),
    ("OptC_straddle_Y11.5 (dp=52,92, dx=6)", 11.5, 52.0, 92.0, 6.0),
]:
    print(f"\n--- {label} ---")
    p_leaf = p_hp + ((yl - p_hp[1]) / u_hp[1]) * u_hp
    for side_nm, dp in (("L_cradle", dpL), ("R_cradle_mirror", dpR)):
        ps = p_leaf + dp * ez_hp + dx * ex_w - 2.5 * u_hp
        wc = (corners @ R_hp.T) + ps
        if "mirror" in side_nm: wc[:, 1] *= -1
        # Check torso margin at min/max Z & mid Z
        worst = 999.0; worst_info = ""
        for p in wc:
            pts = slice_pts(["torso", "pelvis"], p[2])
            if pts is None: continue
            # Check max Y at nearby X and max X at nearby Y
            mx_y = pts[np.abs(pts[:,0]-p[0]) < 8.0, 1]
            mx_x = pts[np.abs(pts[:,1]-p[1]) < 8.0, 0]
            gy = (min(mx_y.max()-p[1], p[1]-mx_y.min())) if len(mx_y) else -99
            gx = (min(mx_x.max()-p[0], p[0]-mx_x.min())) if len(mx_x) else -99
            g = min(gy, gx)
            if g < worst: worst = g; worst_info = f"pt={np.round(p,1).tolist()} gx={gx:+.1f} gy={gy:+.1f}"
        print(f"  {side_nm:16s}: X[{wc[:,0].min():+5.1f},{wc[:,0].max():+5.1f}] Y[{wc[:,1].min():+5.1f},{wc[:,1].max():+5.1f}] Z[{wc[:,2].min():5.1f},{wc[:,2].max():5.1f}] | min_margin={worst:+5.1f}mm ({worst_info})")
    # Check L vs R servo body Z separation!
    psL = p_leaf + dpL * ez_hp + dx * ex_w - 2.5 * u_hp
    psR = p_leaf + dpR * ez_hp + dx * ex_w - 2.5 * u_hp
    cL = (corners @ R_hp.T) + psL
    cR = (corners @ R_hp.T) + psR; cR[:,1] *= -1
    print(f"  L/R Z-gap between cradles: {cR[:,2].min() - cL[:,2].max():+5.1f} mm")

print("\n=== 2) HIP_PITCH SWEPT ROD CORRIDORS FOR FULL [-100°..+85°] (OptA_Y13 & OptB_Y5.5) ===")
for nm_opt, yl, dpL, dpR, dx in [("OptB_Y5.5", 5.5, 54.0, 94.0, 8.0), ("OptC_Y11.5", 11.5, 52.0, 92.0, 6.0), ("OptA_Y13", 13.0, 54.0, 94.0, 8.0)]:
    p_leaf = p_hp + ((yl - p_hp[1]) / u_hp[1]) * u_hp
    print(f"\n--- {nm_opt} (p_leaf={np.round(p_leaf,1).tolist()}) ---")
    for rnm, dp, th0_deg in (("L_hip", dpL, 146.1), ("R_hip", dpR, 149.6)):
        xs_346, ys_346, xs_312, ys_312, xs_300, ys_300 = [], [], [], [], [], []
        # Test true Q1 range: -100°..+85° (and note old BWD design was q_mid = -25.5° of [-97°..+46°]!)
        for q in range(-100, 86, 5):
            # Test BOTH th = th0_deg - q AND check crank gamma angle!
            th = math.radians(th0_deg - q)
            off = 10.0 * (math.cos(th)*ex_w + math.sin(th)*ez_hp)
            ps = p_leaf + dp * ez_hp + dx * ex_w + 3.1 * u_hp + off
            pj = p_leaf + 3.1 * u_hp + off
            for zq, ax, ay in ((346.0, xs_346, ys_346), (312.0, xs_312, ys_312), (300.0, xs_300, ys_300)):
                t = (zq - pj[2]) / (ps[2] - pj[2])
                if 0.0 <= t <= 1.0:
                    ax.append(pj[0] + t*(ps[0]-pj[0]))
                    ay.append(pj[1] + t*(ps[1]-pj[1]))
        # Check perpendicular transmission angle gamma (must NOT hit 0° or 180° = dead center!)
        # Wait: parallel 4-bar has lever angle relative to rod vector = theta - phi_rod!
        phi_rod = math.degrees(math.atan2(dp, dx))
        g_min = min(abs(math.sin(math.radians((th0_deg - q) - phi_rod))) for q in range(-100, 86, 5))
        q_dead = th0_deg - phi_rod
        print(f"  {rnm}: phi_rod={phi_rod:5.1f}° | sin(gamma)_min={g_min:.3f} (dead@q={q_dead:+.1f}°!) | Z346 X[{min(xs_346):+5.1f},{max(xs_346):+5.1f}] Y[{min(ys_346):+5.1f},{max(ys_346):+5.1f}] | Z312 X[{min(xs_312):+5.1f},{max(xs_312):+5.1f}] Y[{min(ys_312):+5.1f},{max(ys_312):+5.1f}]")
        # Also test q_mid = -7.5° (center of -100°..+85°!) -> th0 = phi_rod + 90 - 7.5!
        th_opt = phi_rod + 90.0 - 7.5
        if th_opt > 180: th_opt -= 180
        g_opt = min(abs(math.sin(math.radians((th_opt - q) - phi_rod))) for q in range(-100, 86, 5))
        print(f"    -> Optimal th0={th_opt:5.1f}° gives sin(gamma)_min={g_opt:.3f} (gamma_min={math.degrees(math.asin(g_opt)):.1f}°)!")

print("\n=== 3) CHECK THIGH_L / SHIN_L / ANKLE_L CLEARANCE AT EXACT 625ZZ HEIGHTS ===")
# Check true X,Y cavity for knee & ankle cheek widths (c_in=6.0, c_out=12.0 around Y=60.23 -> Y=[48.2..72.2])
for lbl, gn, z in [("thigh_L@knee", ["thigh_L"], 148.5), ("shin_L@knee", ["shin_L"], 148.5),
                   ("shin_L@ank", ["shin_L"], 35.4), ("ankle_L@ank", ["ankle_L"], 35.4),
                   ("foot_L@ank", ["foot_L"], 35.4), ("shin_L@Z46", ["shin_L"], 46.0),
                   ("shin_L@Z60", ["shin_L"], 60.0), ("shin_L@Z78", ["shin_L"], 78.5)]:
    pts = slice_pts(gn, z)
    if pts is not None:
        print(f"  {lbl:14s}: X[{pts[:,0].min():+5.1f},{pts[:,0].max():+5.1f}] Y[{pts[:,1].min():+5.1f},{pts[:,1].max():+5.1f}]")

print("\n=== 4) CHECK PELVIS / HIP_ROLL RAW SHELL CLEARANCE ACROSS -10°..+25° ===")
# Check BOTH thigh_L AND pelvis/hip_pitch_L raw mesh signed distance / bounds!
p_hr = np.array(AXES["hip_roll"][0], float)
th_m = trimesh.Trimesh(groups["thigh_L"].vertices, groups["thigh_L"].faces, process=False)
pel_m = trimesh.Trimesh(groups["pelvis"].vertices, groups["pelvis"].faces, process=False)
# Check actual gap between medial thigh_L vertices and pelvis surface!
tv = th_m.vertices
sub_t = tv[(tv[:,2] > 215.0) & (tv[:,1] < 50.0)][::max(1, len(tv)//2000)]
pel_max_y_by_z = {}
for z in range(250, 320):
    pts = slice_pts(["pelvis"], z)
    if pts is not None: pel_max_y_by_z[z] = float(pts[:,1].max())
for deg in (-8, -5, 0, 5, 8.5, 10, 12, 15, 20, 25):
    R = Rotation.from_rotvec([math.radians(deg), 0, 0]).as_matrix()
    rt = (sub_t - p_hr) @ R.T + p_hr
    min_g = 999.0; wp = None
    for p in rt:
        zi = int(round(p[2]))
        if zi in pel_max_y_by_z:
            g = p[1] - pel_max_y_by_z[zi]
            if g < min_g: min_g = g; wp = np.round(p, 1).tolist()
    print(f"  hr={deg:+5.1f}°: thigh_minY={rt[:,1].min():5.1f} | thigh_maxZ={rt[:,2].max():5.1f} | gap_to_pelvis={min_g:+5.1f}mm @ {wp}")
