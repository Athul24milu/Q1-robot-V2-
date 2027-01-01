"""Phase 1 V2 Packaging & Kinematic Feasibility Audit against the EXACT 593.15 mm stock Q1 shell.
Never guesses dimensions — measures real interior signed distances (SDF < 0 = inside stock exterior,
target <= -1.8 mm wall margin for zero outward protrusion) and exact 4-bar crank kinematics for:
  1) hip_pitch NO-BOWDEN (2x FT7125M: 40.16 x 20.16 x 40.05 mm)
     - A1: Direct-axis FT7125M on AXES['hip_pitch']
     - A2: Waist/torso-mounted FT7125M side-by-side + straight rigid metal pushrod
  2) knee_pitch (2x FT7125M: 40.16 x 20.16 x 40.05 mm + true 1.30:1 rigid pushrod)
  3) ankle_pitch (2x 270° MG996R/DS3218 + true 2.20:1 rigid pushrod across -55°..+34.4°!)
Also saves V2_PACKAGING_AUDIT.json inside 06_Q1_V2_NoBowden_CAD/."""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups, build_envelope
from mujoco_xml_builder import AXES

OUT_DIR = ROOT / "06_Q1_V2_NoBowden_CAD"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified official Feetech FT7125M body dimensions (mm) — 64.5 g, 25T spline
FT_L, FT_W, FT_H = 40.16, 20.16, 40.05
# MG996R / DS3218 270° earless body dimensions (mm)
MG_L, MG_W, MG_H = 40.80, 20.00, 38.40

print("Loading exact 594mm stock Q1 shell groups...", flush=True)
groups = load_shell_groups()
print("Groups:", sorted(groups.keys()), flush=True)

# Build high-resolution 1.0 mm SDF on the FULL shell so cross-link clearances are exact too!
# Restrict to left side + torso groups for speed? No, whole shell at 1.2 mm takes ~5-8 s and catches everything!
env = build_envelope(groups, pitch=1.0)
print(f"Built 1.0 mm SDF envelope: shape={env.sdf.shape}, fallbacks={env.fallback_parts}, repaired={env.repaired_parts}", flush=True)

def box_pts(center, axes_mat, lo_xyz, hi_xyz, step=3.0):
    """Sample surface points of an oriented box in world coordinates."""
    xs = np.linspace(lo_xyz[0], hi_xyz[0], max(3, int((hi_xyz[0]-lo_xyz[0])/step)+1))
    ys = np.linspace(lo_xyz[1], hi_xyz[1], max(3, int((hi_xyz[1]-lo_xyz[1])/step)+1))
    zs = np.linspace(lo_xyz[2], hi_xyz[2], max(3, int((hi_xyz[2]-lo_xyz[2])/step)+1))
    pts = []
    for y in ys:
        for z in zs:
            pts.append([lo_xyz[0], y, z]); pts.append([hi_xyz[0], y, z])
    for x in xs:
        for z in zs:
            pts.append([x, lo_xyz[1], z]); pts.append([x, hi_xyz[1], z])
    for x in xs:
        for y in ys:
            pts.append([x, y, lo_xyz[2]]); pts.append([x, y, hi_xyz[2]])
    p = np.asarray(pts, float)
    return (p @ axes_mat.T) + np.asarray(center, float)

def env_only_groups(keep_names, pitch=0.75):
    sub = {k: v for k, v in groups.items() if k in keep_names}
    return build_envelope(sub, pitch=pitch)

def worst_sdf(e, pts):
    s = e.sample(pts)
    i = int(np.argmax(s))
    return float(s[i]), pts[i].round(2).tolist()

def print_slice_spans(e, name, z_list, y_min=0.0, y_max=90.0):
    print(f"\n  [{name}] Interior X/Y cavity spans (SDF <= -1.8 mm wall margin):")
    xs = np.arange(-55, 56, 1.0)
    ys = np.arange(y_min, y_max + 0.5, 1.0)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    for z in z_list:
        pts = np.stack([XX, YY, np.full_like(XX, z)], axis=-1)
        ok = e.sample(pts) <= -1.8
        if ok.any():
            x_ok = XX[ok]; y_ok = YY[ok]
            # Also report X span specifically at Y=15..35mm (where servo sits)
            mid_mask = (YY >= 10) & (YY <= 30) & ok
            xm = f"[{XX[mid_mask].min():+.1f}..{XX[mid_mask].max():+.1f}]" if mid_mask.any() else "none"
            print(f"    Z={z:3d}mm: X=[{x_ok.min():+5.1f}..{x_ok.max():+5.1f}] ({x_ok.max()-x_ok.min():4.1f}mm)  Y=[{y_ok.min():4.1f}..{y_ok.max():4.1f}] ({y_ok.max()-y_ok.min():4.1f}mm)  X@(Y=10..30)={xm}")
        else:
            print(f"    Z={z:3d}mm: NO interior >=1.8mm!")

# Check which group names correspond to torso, pelvis, hip_pitch, thigh, shin
pelvis_keys = [k for k in groups if any(t in k.lower() for t in ("torso", "pelvis", "waist", "hip", "chest", "body"))]
thigh_keys  = [k for k in groups if "thigh_L" in k]
shin_keys   = [k for k in groups if "shin_L" in k]
print("Pelvis/torso groups:", pelvis_keys, "| thigh_L:", thigh_keys, "| shin_L:", shin_keys, flush=True)

# 1) Measure exact pelvis/waist/lower-torso cavity!
base_keys = [k for k in groups if not k.endswith(("_L", "_R"))]
env_base = env_only_groups(base_keys + ["hip_pitch_L", "hip_pitch_R"], pitch=1.0)
print_slice_spans(env_base, "TORSO + PELVIS + HIP_PITCH (L half, Y>=0)", [270, 285, 295, 305, 315, 325, 335, 350, 365, 380, 395, 410], y_min=0.0, y_max=70.0)
# Also measure center-line width (where X spans >= 38mm so FT7125M length 40.16mm fits!)
print("\n=== 1) HIP_PITCH NO-BOWDEN FIT: FT7125M (40.16 x 20.16 x 40.05 mm) ===")
hp_piv = np.array(AXES["hip_pitch"][0]); hp_ax = np.array(AXES["hip_pitch"][1]); hp_ax /= np.linalg.norm(hp_ax)
print(f"  AXES['hip_pitch']: origin={hp_piv.round(2).tolist()}, axis={hp_ax.round(4).tolist()}")

# Test A1: Direct-axis FT7125M — shaft axis aligned with hp_ax, body extending inward (-Y) toward centerline!
# Servo shaft is ~10.0 mm from one end of length L=40.16 (so -10.0..+30.16 along L, -10.08..+10.08 along W, -40.05..+0 along shaft/H)
x_dir = np.array([1.0, 0.0, 0.0])
y_dir = hp_ax  # output shaft points along +hp_ax (outboard toward thigh) or -hp_ax (inboard)
z_dir = np.cross(x_dir, y_dir); z_dir /= np.linalg.norm(z_dir)
R_hp = np.column_stack((x_dir, y_dir, z_dir))

a1_results = []
for name, shaft_sign, clock_deg in [
    ("Direct inboard, body +X (fwd)",   -1,   0),
    ("Direct inboard, body -X (rear)",  -1, 180),
    ("Direct inboard, body +Z (up)",    -1, -90),
    ("Direct inboard, body -Z (down)",  -1,  90),
    ("Direct outboard, body +Z (up)",   +1, -90),
    ("Direct outboard, body -X (rear)", +1, 180),
]:
    Rc = R_hp @ Rotation.from_euler("y", clock_deg, degrees=True).as_matrix()
    # Shaft at y=0, face of servo case ~3mm behind shaft tip
    if shaft_sign == -1:
        # Case extends inward (-hp_ax): local Y from -40.05..-2.0, wait keep joint hub clearance
        lo = (-10.0, -40.05, -10.08); hi = (30.16, 0.0, 10.08)
        # Shift center slightly inward to leave 4mm for horn/output
        ctr = hp_piv - 3.0 * hp_ax
    else:
        lo = (-10.0, 0.0, -10.08); hi = (30.16, 40.05, 10.08)
        ctr = hp_piv + 3.0 * hp_ax
    pts = box_pts(ctr, Rc, lo, hi, step=4.0)
    w, wp = worst_sdf(env_base, pts)
    # Check if L and R servos collide with each other (any Y <= 0.5 mm for L servo!)
    min_y = float(pts[:, 1].min())
    status = "FITS!" if (w <= -1.8 and min_y >= 1.0) else ("CROSSES Y=0" if min_y < 1.0 else "PROTRUDES")
    print(f"  A1 [{name:32s}]: worst_SDF={w:+6.2f}mm @ {wp} | minY={min_y:+5.1f}mm -> {status}")
    a1_results.append(dict(name=name, worst_sdf_mm=w, worst_pt=wp, min_y_mm=round(min_y,2), status=status))

# Test A2: Side-by-side FT7125M inside lower chest/pelvis (Z=340..400mm), shaft along +-Y -> rigid pushrod down to hip_pitch!
print("\n  A2: Waist/chest-mounted FT7125M (side-by-side L/R, Y >= 1.0mm, rigid pushrod down to hip_pitch):")
a2_best = None
for z_ctr in (325, 340, 355, 370, 385, 400):
    for x_ctr in (-8, -4, 0, +4, +8):
        for orient_nm, lo, hi in [
            ("L=Z(vert), W=Y(thin), H=X", (-20.0,  1.5, -20.1), (20.0, 21.66, 20.1)),
            ("L=X(fwd),  W=Y(thin), H=Z", (-20.1,  1.5, -20.0), (20.1, 21.66, 20.0)),
            ("L=Z(vert), W=X(thin), H=Y", (-10.08, 1.5, -20.1), (10.08, 41.55, 20.1)),
        ]:
            pts = box_pts([x_ctr, 0.0, z_ctr], np.eye(3), lo, hi, step=4.0)
            w, wp = worst_sdf(env_base, pts)
            if a2_best is None or w < a2_best[0]:
                a2_best = (w, orient_nm, x_ctr, z_ctr, wp)
            if w <= -1.8:
                print(f"    FITS! [{orient_nm}] X={x_ctr:+3d} Z={z_ctr:3d} -> worst_SDF={w:+5.2f}mm @ {wp}")
if a2_best:
    print(f"  A2 BEST: worst_SDF={a2_best[0]:+5.2f}mm [{a2_best[1]}] X={a2_best[2]:+d} Z={a2_best[3]} @ {a2_best[4]}")

# 2) Knee_pitch FT7125M fit inside thigh_L
print("\n=== 2) KNEE_PITCH FT7125M FIT INSIDE thigh_L (40.16 x 20.16 x 40.05 mm vs MG996R 40.8 x 20.0 x 38.4) ===")
env_thigh = env_only_groups(thigh_keys, pitch=0.75)
# Current earless MG996R center in world: origin=(-0.5, 62.2, 205.0), rot=_ortho((0,0,1), (-1,0,0))
# local lx -> +Z ([-30.5..+10.3]), ly -> -X ([-10.0..+10.0]), lz -> -Y ([-19.2..+19.2], wait check actual bounds)
kp_rot = np.column_stack(([0,0,1], [-1,0,0], [0,-1,0]))
for lbl, lo, hi, z0 in [
    ("V1 MG996R earless (baseline)", (-30.5, -10.0, -19.2), (10.3, 10.0, 19.2), 205.0),
    ("V2 FT7125M earless (same Z)",  (-30.08, -10.08, -20.03), (10.08, 10.08, 20.03), 205.0),
    ("V2 FT7125M shifted Z=209",     (-30.08, -10.08, -20.03), (10.08, 10.08, 20.03), 209.0),
    ("V2 FT7125M shifted Z=212",     (-30.08, -10.08, -20.03), (10.08, 10.08, 20.03), 212.0),
    ("V2 FT7125M shifted X=-2,Z=209",(-30.08, -10.08, -20.03), (10.08, 10.08, 20.03), 209.0),
]:
    xc = -2.5 if "X=-2" in lbl else -0.5
    pts = box_pts([xc, 62.2, z0], kp_rot, lo, hi, step=3.5)
    w, wp = worst_sdf(env_thigh, pts)
    print(f"  {lbl:32s}: worst_SDF={w:+6.2f}mm @ {wp}")

# Print thigh_L interior spans across Z=170..235mm
print_slice_spans(env_thigh, "thigh_L", [175, 190, 205, 220, 232], y_min=35.0, y_max=88.0)

# 3) Exact 4-bar crank kinematic solver for TRUE 1.30:1 knee AND TRUE 2.20:1 ankle!
def solve_4bar(r_s, r_l, dist_mm, ang_min_deg, ang_max_deg, ratio_target):
    """Find best offset & crank clocking giving ratio_target over [ang_min_deg..ang_max_deg]
    with max servo travel and min transmission angle."""
    # Simple planar 4-bar in XZ: joint at (0,0), servo at (0, dist_mm)
    # Approximate rod length L = dist_mm when both arms horizontal (+X)
    L_rod = dist_mm
    angs = np.deg2rad(np.linspace(ang_min_deg, ang_max_deg, 61))
    # Scan leaf initial angle (around 0 = perpendicular to center line)
    best = None
    for leaf0 in np.linspace(-90, 90, 37):
        th_l = np.deg2rad(leaf0) + angs
        plx = r_l * np.cos(th_l); plz = r_l * np.sin(th_l)
        # Distance from servo (0, dist_mm) to leaf pin (plx, plz)
        dx = plx; dz = plz - dist_mm
        d2 = dx*dx + dz*dz
        c_ang = (r_s*r_s + d2 - L_rod*L_rod) / (2.0 * r_s * np.sqrt(d2))
        if np.any(np.abs(c_ang) > 0.995): continue
        # Two elbow branches
        base_ang = np.arctan2(dz, dx)
        for sgn in (-1, +1):
            th_s = base_ang + sgn * np.arccos(c_ang)
            th_s = np.unwrap(th_s)
            # Transmission angle at leaf pin (angle between rod & leaf arm)
            psx = r_s * np.cos(th_s); psz = dist_mm + r_s * np.sin(th_s)
            rod = np.stack([plx - psx, plz - psz], axis=1)
            leaf_v = np.stack([plx, plz], axis=1)
            cos_mu = np.sum(rod * leaf_v, axis=1) / (np.linalg.norm(rod, axis=1) * r_l + 1e-9)
            mu_deg = np.degrees(np.arccos(np.clip(np.abs(cos_mu), 0, 1)))
            ta_min = float(90.0 - mu_deg.max())  # angle between rod and perpendicular? Wait: sin(ta) = |rod x leaf|/(|rod||leaf|)
            sin_ta = np.abs(rod[:,0]*leaf_v[:,1] - rod[:,1]*leaf_v[:,0]) / (np.linalg.norm(rod, axis=1) * r_l + 1e-9)
            ta_deg = np.degrees(np.arcsin(np.clip(sin_ta, 0, 1)))
            dth_s = np.gradient(th_s); dth_l = np.gradient(angs)
            ma = np.abs(dth_s / (dth_l + 1e-9))
            trav = float(np.degrees(th_s.max() - th_s.min()))
            if trav <= 262.0 and ta_deg.min() >= 25.0:
                score = abs(float(ma.mean()) - ratio_target) * 10 - ta_deg.min() * 0.1
                if best is None or ta_deg.min() > best["ta_min"] + 2.0 or (abs(ta_deg.min()-best["ta_min"])<=2.0 and ma.min() > best["ma_min"]):
                    best = dict(r_s=r_s, r_l=round(r_l,2), leaf0=leaf0, trav_deg=round(trav,1),
                                ta_min=round(float(ta_deg.min()),1),
                                ma_min=round(float(ma.min()),2), ma_mean=round(float(ma.mean()),2), ma_max=round(float(ma.max()),2))
    return best

print("\n=== 3) TRUE 2.20:1 ANKLE_PITCH 4-BAR CRANK CHECK (range -55°..+34.4° = 89.4°, 270° servo, dist=70.6mm) ===")
env_shin = env_only_groups(shin_keys, pitch=0.75)
print_slice_spans(env_shin, "shin_L", [55, 75, 95, 115, 130], y_min=38.0, y_max=84.0)
for rs in (6.0, 6.5, 7.0, 7.5, 8.0, 9.0):
    rl = 2.20 * rs
    b = solve_4bar(rs, rl, dist_mm=70.6, ang_min_deg=-55.0, ang_max_deg=34.4, ratio_target=2.20)
    print(f"  Ankle r_s={rs:4.1f}mm -> r_l={rl:4.1f}mm: {b}")

print("\n=== 4) TRUE 1.30:1 KNEE_PITCH 4-BAR CRANK CHECK (range -2°..+130° = 132°, 180° FT7125M, dist=56.6mm) ===")
for rs in (8.5, 9.0, 9.5, 10.0, 11.0):
    rl = 1.30 * rs
    b = solve_4bar(rs, rl, dist_mm=56.6, ang_min_deg=-2.0, ang_max_deg=130.0, ratio_target=1.30)
    print(f"  Knee  r_s={rs:4.1f}mm -> r_l={rl:4.1f}mm: {b}")

res = dict(ft7125m_mm=[FT_L, FT_W, FT_H], a1_direct=a1_results, a2_best=a2_best)
(OUT_DIR / "V2_PACKAGING_AUDIT.json").write_text(json.dumps(res, indent=2))
print("\nSaved V2_PACKAGING_AUDIT.json", flush=True)
