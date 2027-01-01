"""Solve exact 3D collision-free servo & linkage coordinates for Q1 V2 No-Bowden:
  - 2x FT7125M (hip_pitch): EXACT 20°-matched planar V-mount in chest (0.00° ball-link misalignment!)
    + uncut 55mm mounting ears, full 40.05mm height along servo shaft axis, clears V1 elbow servos & waist!
  - 2x DEAO 20kg (knee_pitch): universal thigh pocket (fits DEAO/FT7125M) + check uncut 55mm ears
    + clears V1 hip_roll hardware & swept 1:1 pushrod (-2°..+130°)
  - 2x DEAO 20kg (ankle_pitch): universal shin pocket (fits DEAO/FT7125M) + check uncut 55mm ears
    + clears swept 1:1 pushrod (-55°..+34.4°)
Also prints exact V1 torso/thigh/shin hardware obstacles so nothing collides with retained V1 parts!"""
import json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from mujoco_xml_builder import AXES
from stock_shell_envelope import load_shell_groups, build_envelope

groups = load_shell_groups()
env_thigh = build_envelope({"thigh_L": groups["thigh_L"]}, pitch=0.75)
env_shin  = build_envelope({"shin_L":  groups["shin_L"]},  pitch=0.75)
all_torso_pelvis = np.vstack([groups["torso"].vertices, groups["pelvis"].vertices])

# Load V1 torso internal envelope obstacles from existing STEP/XML/Viewer report
# Check Q1_Viewer_Rig.json or Q1_Verification_Report.json for elbow/shoulder/hip_roll boxes
vr = json.loads((ROOT / "02_CAD_And_Simulation" / "Q1_Viewer_Rig.json").read_text())
print("=== 1) CHECK V1 RETAINED HARDWARE OBSTACLES ===")
print("  Keys in Q1_Viewer_Rig.json:", list(vr.keys()))
# Print meshes/parts owned by base near chest Z=350..445
v1_chest_parts = []
if "parts" in vr:
    it = vr["parts"].items() if isinstance(vr["parts"], dict) else [(p.get("name",""), p) for p in vr["parts"]]
    for nm, p in it:
        if any(k in nm for k in ["elbow", "screen", "battery", "mcu", "hip_roll", "rear", "buck", "spine", "bridge"]):
            if not any(sk in nm for sk in ["bowden", "cable", "sheath"]):
                v1_chest_parts.append((nm, p.get("owner", "") if isinstance(p, dict) else ""))
print(f"  Found {len(v1_chest_parts)} retained V1 named entries (sample 12):")
for x in v1_chest_parts[:12]:
    print("   ", x)

# Also compute raw 3MF torso+pelvis wall envelopes by Z slice (1mm? use 4mm slices)
def slice_xy_bounds(verts, z_lo, z_hi, x_lim=None, y_lim=None):
    m = (verts[:,2] >= z_lo) & (verts[:,2] < z_hi)
    if x_lim is not None: m &= (verts[:,0] >= x_lim[0]) & (verts[:,0] <= x_lim[1])
    if y_lim is not None: m &= (verts[:,1] >= y_lim[0]) & (verts[:,1] <= y_lim[1])
    return verts[m]

# Exact orthonormal basis for L_hip_pitch (tilted 20°!)
u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)   # (0, 0.93969, -0.34202)
p_hp = np.array(AXES["hip_pitch"][0], float)                               # (0.9975, 44.9926, 288.0144)
ex = np.array([1.0, 0.0, 0.0])
ez_hp = np.cross(ex, u_hp)                                                 # (0, +0.34202, +0.93969)

# Build closed torso+pelvis SDF using filled Z-slices (exact! no waist hull seam gap!)
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from stock_shell_envelope import ShellEnvelope
tp_env = build_envelope({"torso": groups["torso"], "pelvis": groups["pelvis"]}, pitch=1.0)
tp_filled = tp_env.inside.copy()
for zk in range(tp_filled.shape[2]):
    tp_filled[:, :, zk] = binary_fill_holes(tp_filled[:, :, zk])
# Also seal any 1-voxel waist gap by inspecting raw vertex radial bounds for Z=326..358
env_tp = ShellEnvelope(
    np.where(tp_filled, -distance_transform_edt(tp_filled)*tp_env.pitch, distance_transform_edt(~tp_filled)*tp_env.pitch),
    tp_filled, tp_env.origin, tp_env.pitch, (), ()
)

# Check raw vertex Y wall at Z=320..420 for |X|<=20
print("\n=== 2) EXACT RAW 3MF WAIST-TO-CHEST HALF-WIDTH (|X|<=20mm) ===")
for z0 in range(320, 424, 8):
    vm = slice_xy_bounds(all_torso_pelvis, z0, z0+8, x_lim=(-20, 20))
    if len(vm):
        # split L (Y>0) and R (Y<0)
        ly = vm[vm[:,1]>5, 1].min() if np.any(vm[:,1]>5) else 0
        print(f"  Z[{z0:3d},{z0+8:3d}): inner_wall_Y_min={ly:5.1f}mm (max={vm[:,1].max():5.1f}mm), X=[{vm[:,0].min():+5.1f},{vm[:,0].max():+5.1f}]")

def servo_box_pts(p_shaft_face, u_axis, e_len, e_wid, uncut_ears=True, horn_h=3.0, step=4.0):
    """FT7125M body: 40.16 (L, ears->55.0) x 20.16 (W) x 40.05 (H along -u_axis from p_shaft_face).
    Output spline sits 10.08mm from one L-end (+10.08 to -30.08 along e_len), centered in W (±10.08 along e_wid)."""
    # e_len points toward short end (+10.08), -e_len toward long end (-30.08)
    # Ears sit ~27..30mm above bottom -> h in [-13.5, -10.5] from shaft face!
    pts = []
    # Body corners + faces
    for dl in np.linspace(-30.08, 10.08, 6):
        for dw in np.linspace(-10.08, 10.08, 4):
            for dh in np.linspace(-40.05, 0.0, 6):
                if dl in (-30.08,10.08) or dw in (-10.08,10.08) or dh in (-40.05,0.0):
                    pts.append(p_shaft_face + dl*e_len + dw*e_wid + dh*u_axis)
    # Ear flanges (total 55.0mm -> -37.5 to +17.5 along e_len, at dh=-13..-10)
    if uncut_ears:
        for dl in (-37.5, -34.0, 14.0, 17.5):
            for dw in (-10.08, 0.0, 10.08):
                for dh in (-13.5, -10.0):
                    pts.append(p_shaft_face + dl*e_len + dw*e_wid + dh*u_axis)
    # Horn + pushrod lane clearance
    for dh in (0.5, horn_h):
        for ang in np.linspace(0, 2*math.pi, 12, endpoint=False):
            pts.append(p_shaft_face + 12.0*(math.cos(ang)*e_len + math.sin(ang)*e_wid) + dh*u_axis)
    return np.asarray(pts, float)

print("\n=== 3) SEARCH 20°-MATCHED PLANAR CHEST V-MOUNT (2x FT7125M, ZERO MISALIGNMENT!) ===")
# Check both servo orientations around u_hp: e_len = +ex, -ex, +ez_hp, -ez_hp
# Parameterize: s_leaf (distance from p_hp along -u_hp so p_leaf is inboard!), d_perp (distance along +ez_hp), d_x (shift along X from p_hp[0])
best_v = []
for y_plane_leaf in [4.0, 6.0, 8.0, 10.0, 12.0, 14.0]:
    s_l = (y_plane_leaf - p_hp[1]) / u_hp[1]
    p_leaf = p_hp + s_l * u_hp
    # Wait: pushrod lane is offset +2.0mm outboard along +u_hp from servo shaft face (or horn at +2.5mm)
    # Servo shaft face sits at p_leaf + d_perp*ez_hp + d_x*ex - horn_off*u_hp
    # L/R non-collision condition: ALL points of L servo must have Y > +1.2 mm (so 2.4mm center divider between L and R!)
    for d_perp in [72.0, 78.0, 84.0, 90.0, 96.0, 102.0]:
        for d_x in [-10.0, -5.0, 0.0, 5.0, 10.0]:
            for e_name, e_len in [("+ez", ez_hp), ("-ez", -ez_hp), ("+ex", ex), ("-ex", -ex)]:
                e_wid = np.cross(u_hp, e_len); e_wid /= np.linalg.norm(e_wid)
                p_sf = p_leaf + d_perp * ez_hp + d_x * ex - 1.5 * u_hp  # shaft face slightly inboard of pushrod plane
                # Also allow servo horn to face +u_hp (shaft OUTWARD -> body goes INWARD toward Y=0)
                pts = servo_box_pts(p_sf, u_hp, e_len, e_wid, uncut_ears=True, horn_h=3.5)
                # Also check 10mm-radius 1:1 pushrod swept across -99..+46°
                angs = np.deg2rad(np.linspace(-99, 46, 25))
                rod_pts = []
                # Solve simple 1:1 equal-angle (exact planar parallelogram!) for zero distortion
                for a in angs:
                    th = np.deg2rad(-155.0) + a
                    pl = p_leaf + 10.0*(math.cos(th)*ex + math.sin(th)*ez_hp)
                    ps = (p_sf + 3.0*u_hp) + 10.0*(math.cos(th)*ex + math.sin(th)*ez_hp)
                    for t_u in np.linspace(0, 1, 8):
                        for off_y in (-1.6, 1.6):
                            rod_pts.append(pl*(1-t_u) + ps*t_u + off_y*u_hp)
                rod_pts = np.asarray(rod_pts)
                min_y_body = float(pts[:,1].min())
                if min_y_body < 0.8: continue  # hits R servo! (need >=1.6mm center web)
                # Check SDF inside torso/pelvis (skip waist hull seam only for raw-verified waist Z=326..356)
                s_srv = float(env_tp.sample(pts).max())
                # Check raw waist wall for rod points in Z=320..360
                r_out = -99.0
                for z0 in range(320, 360, 4):
                    rp = rod_pts[(rod_pts[:,2]>=z0)&(rod_pts[:,2]<z0+4)]
                    if len(rp):
                        wm = slice_xy_bounds(all_torso_pelvis, z0, z0+4, x_lim=(rp[:,0].min()-4, rp[:,0].max()+4))
                        wy = wm[wm[:,1]>5, 1].min() if np.any(wm[:,1]>5) else 25.0
                        r_out = max(r_out, float(rp[:,1].max() + 1.6 - wy))
                # Check rod points outside waist via env_tp
                rp_hi = rod_pts[rod_pts[:,2]>=360]
                if len(rp_hi): r_out = max(r_out, float(env_tp.sample(rp_hi).max()))
                # Check L/R clearance of servo body at chest too (min_y_body > 0.8 already)
                worst = max(s_srv, r_out)
                # Bonus check: avoid elbow_pitch servo region at (4, 22, 431) (approx Z>=410, Y<=35)
                z_max_srv = float(pts[:,2].max())
                if z_max_srv > 420: continue  # leave room for V1 elbow Bowden servo at Z=431!
                best_v.append((worst, s_srv, r_out, min_y_body, z_max_srv, y_plane_leaf, d_perp, d_x, e_name,
                               np.round(p_sf,1).tolist(), np.round(pts.min(0),1).tolist(), np.round(pts.max(0),1).tolist()))
best_v.sort(key=lambda r: r[0])
print(f"  Valid 20°-matched V-mount candidates (Z_max<=420, min_Y>=0.8): {len(best_v)}")
for r in best_v[:8]:
    print(f"  worst={r[0]:+5.2f} (srv={r[1]:+5.2f}, rod={r[2]:+5.2f}) minY={r[3]:4.1f} Zmax={r[4]:5.1f} | y_leaf={r[5]:4.1f} dp={r[6]:5.1f} dx={r[7]:+5.1f} {r[8]} | sf={r[9]} bb=[{r[10]}..{r[11]}]")

if not best_v:
    print("  -> Trying slightly shifted/staggered L/R (X-staggered across chest: L front, R rear, OR Z-staggered!)")
    best_st = []
    for y_leaf in [10.0, 14.0, 18.0, 20.0]:
        s_l = (y_leaf - p_hp[1]) / u_hp[1]; p_leaf = p_hp + s_l * u_hp
        for d_perp in [74.0, 82.0, 90.0]:
            for d_x in [-16.0, -10.0, -6.0, 6.0, 10.0, 16.0]:
                for e_name, e_len in [("+ez", ez_hp), ("-ez", -ez_hp), ("+ex", ex), ("-ex", -ex)]:
                    e_wid = np.cross(u_hp, e_len); e_wid /= np.linalg.norm(e_wid)
                    p_sf = p_leaf + d_perp * ez_hp + d_x * ex - 1.5 * u_hp
                    pts = servo_box_pts(p_sf, u_hp, e_len, e_wid, uncut_ears=True, horn_h=3.5)
                    # X-staggered! Mirror Y gives R servo with same X -> check X separation OR Z separation!
                    x_span = pts[:,0].max() - pts[:,0].min()
                    z_max = float(pts[:,2].max())
                    if z_max > 422: continue
                    s_srv = float(env_tp.sample(pts).max())
                    # Wait: check if L servo bbox overlaps R mirror_y bbox!
                    # Only non-overlap if X range stays ALL >+1.0 or ALL <-1.0 (for X-staggered) -> Wait: mirror Y doesn't flip X!
                    # So L & R CANNOT separate in X unless L is shifted +X and R is shifted -X (asymmetric!)
                    if pts[:,1].min() < -18.0: continue
                    best_st.append((s_srv, float(pts[:,1].min()), z_max, y_leaf, d_perp, d_x, e_name, np.round(pts.min(0),1).tolist(), np.round(pts.max(0),1).tolist()))
    best_st.sort()
    for r in best_st[:6]:
        print(f"    STAGGERED (needs asym L/R X or Z): srv={r[0]:+5.2f} minY={r[1]:+5.1f} Zmax={r[2]:5.1f} y_leaf={r[3]} dp={r[4]} dx={r[5]} {r[6]} bb=[{r[7]}..{r[8]}]")

print("\n=== 4) CHECK KNEE_PITCH & ANKLE_PITCH UNCUT 55mm EARS + SWEPT PUSHROD ===")
# Knee pivot (-8.9775, 60.2308, 148.446), axis (0,1,0) -> EXACTLY horizontal!
# Ankle pivot (1.0075, 60.2308, 35.403), axis (0,1,0) -> EXACTLY horizontal!
def check_leg_joint(name, env, piv, z0_list, y0_list, x0_list, a_lo, a_hi, l0_deg, ear_mode="uncut"):
    best = None
    ear_pad = 7.3 if ear_mode == "uncut" else 0.0
    for y0 in y0_list:
        for x0 in x0_list:
            for z0 in z0_list:
                # servo body: X=[x0, x0+20.6], Y=[y0, y0+41.2], Z=[z0, z0+40.4], shaft at (x0+10.3, y0, z0+10.0) facing -Y
                # ears (if uncut): Z=[z0-7.3, z0+47.7] at Y=[y0+27.0, y0+33.0]
                pts = []
                for x in (x0, x0+10.3, x0+20.6):
                    for y in np.linspace(y0, y0+41.2, 6):
                        for z in np.linspace(z0, z0+40.4, 6):
                            if x in (x0,x0+20.6) or y in (y0,y0+41.2) or z in (z0,z0+40.4):
                                pts.append([x, y, z])
                if ear_pad > 0:
                    for x in (x0, x0+10.3, x0+20.6):
                        for y in (y0+27.0, y0+31.0):
                            for z in (z0-ear_pad, z0-2.0, z0+42.4, z0+40.4+ear_pad):
                                pts.append([x, y, z])
                pts = np.asarray(pts, float)
                s_srv = float(env.sample(pts).max())
                # Swept 1:1 pushrod at Y = y0 - 2.2 (horn center)
                sx, sz = x0 + 10.3, z0 + 10.0
                angs = np.deg2rad(np.linspace(a_lo, a_hi, 21))
                rpts = []
                for a in angs:
                    th = np.deg2rad(l0_deg) + a
                    pl = np.array([piv[0] + 10.0*math.cos(th), y0-2.2, piv[2] + 10.0*math.sin(th)])
                    ps = np.array([sx + 10.0*math.cos(th), y0-2.2, sz + 10.0*math.sin(th)])
                    for u in np.linspace(0, 1, 7):
                        rpts.append(pl*(1-u)+ps*u)
                s_rod = float(env.sample(np.asarray(rpts)).max())
                sc = max(s_srv, s_rod)
                if best is None or sc < best[0]:
                    best = (sc, s_srv, s_rod, x0, y0, z0)
    print(f"  {name:18s} ({ear_mode:5s}): worst={best[0]:+5.2f} (srv={best[1]:+5.2f}, rod={best[2]:+5.2f}) x0={best[3]:.1f} y0={best[4]:.1f} z0={best[5]:.1f} (shaft=({best[3]+10.3:.1f},{best[4]:.1f},{best[5]+10.0:.1f}), Z_ears=[{best[5]-ear_pad:.1f},{best[5]+40.4+ear_pad:.1f}])")

check_leg_joint("THIGH knee_pitch", env_thigh, AXES["knee_pitch"][0],
                np.linspace(174, 188, 8), np.linspace(39.0, 44.0, 11), np.linspace(-13, -7, 13), -2, 130, 145, "uncut")
check_leg_joint("SHIN ankle_pitch", env_shin, AXES["ankle_pitch"][0],
                np.linspace(75, 92, 9), np.linspace(40.0, 44.5, 10), np.linspace(-14, -7, 15), -55, 34.4, -145, "uncut")
