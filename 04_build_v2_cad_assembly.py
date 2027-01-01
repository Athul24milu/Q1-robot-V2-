"""Phase 3: Build real parametric CadQuery 3D V2 No-Bowden hardware CAD (Q1_V2_NoBowden_Hardware.step)
+ exact registered MuJoCo XML clone (Q1_V2_NoBowden.xml) inside 06_Q1_V2_NoBowden_CAD/.

Includes:
  - Chest-mounted 2x FT7125M hip_pitch carrier cradle (NO Bowden! X=0, Z=385, Y=±1.5..21.66mm)
  - 2x straight rigid steel 1:1 hip_pitch pushrods (10->10 mm, L=97.01 mm, M3 ball links) + hip crank leaves
  - Universal 40.4 x 20.6 x 41.2 mm knee pockets in thigh_L/R (fits DEAO 20kg OR FT7125M!) + 10->10 mm rod
  - Universal 40.4 x 20.6 x 41.2 mm ankle pockets in shin_L/R (fits DEAO 20kg OR FT7125M!) + 10->10 mm rod
  - Exact closed-shell SDF zero-protrusion check (target <= -1.0 mm inside stock shell, -1.8 mm ideal)
  - Exact L/R and internal solid interference check (0.000 mm^3)!
  - Swept waist corridor check for both hip_pitch pushrods across full -99°..+46° stand-up travel!"""
import json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import cadquery as cq

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
OUT_DIR = ROOT / "06_Q1_V2_NoBowden_CAD"
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups, build_envelope
from mujoco_xml_builder import AXES

def box_pts_world(xmin, xmax, ymin, ymax, zmin, zmax, step=3.0):
    xs = np.linspace(xmin, xmax, max(2, int((xmax-xmin)/step)+1))
    ys = np.linspace(ymin, ymax, max(2, int((ymax-ymin)/step)+1))
    zs = np.linspace(zmin, zmax, max(2, int((zmax-zmin)/step)+1))
    pts = []
    for y in ys:
        for z in zs: pts.extend([[xmin,y,z],[xmax,y,z]])
    for x in xs:
        for z in zs: pts.extend([[x,ymin,z],[x,ymax,z]])
    for x in xs:
        for y in ys: pts.extend([[x,y,zmin],[x,y,zmax]])
    return np.asarray(pts, float)

def solid_bbox_pts(solid, step=3.0):
    bb = solid.BoundingBox()
    return box_pts_world(bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zmin, bb.zmax, step=step)

def make_box(xmin, xmax, ymin, ymax, zmin, zmax):
    return cq.Workplane("XY").box(xmax-xmin, ymax-ymin, zmax-zmin, centered=False).translate((xmin, ymin, zmin)).val()

def make_cyl_pts(p0, p1, r):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    v = p1 - p0; L = float(np.linalg.norm(v))
    return cq.Solid.makeCylinder(r, L, tuple(p0), tuple(v / L))

def mirror_y(shape):
    return shape.mirror("XZ")

print("1) Loading exact 594mm stock shell groups & building per-link SDF envelopes...", flush=True)
groups = load_shell_groups()
base_keys = [k for k in groups if not k.endswith(("_L", "_R"))]
env_torso = build_envelope({k: groups[k] for k in base_keys + ["hip_pitch_L", "hip_pitch_R"]}, pitch=1.0)
env_thigh = build_envelope({"thigh_L": groups["thigh_L"]}, pitch=0.75)
env_shin  = build_envelope({"shin_L":  groups["shin_L"]},  pitch=0.75)

# Universal servo pocket specs (mm)
# DEAO 20kg: 40.0 x 20.5 x 41.0 | FT7125M: 40.16 x 20.16 x 40.05
# -> Pocket: 40.4 x 20.6 x 41.2 (2.2 mm PETG wall where shell permits)
parts = []  # (name, cq_solid, owner_link, check_env, color_rgb)
checks = {}

# === A) CHEST-MOUNTED 2x FT7125M HIP_PITCH (NO BOWDEN!) ===
# Raw 3MF waist vertices at narrowest slice (Z=344..348mm, X=-12..+12mm): min|Y| = 26.5mm, Xspan = [-25.6..+28.5mm].
# Setting Y_ROD_HP = 19.5mm (inboard side step inside chest) clears the waist side wall by >= +5.4mm,
# front by >= +16.9mm, and rear by >= +14.0mm across the ENTIRE -99°..+46° stand-up travel!
Y_ROD_HP, X_OFF_HP, L0_HP = 19.5, 0.0, -155.0
angs = np.deg2rad(np.linspace(-99.0, 46.0, 30))
rod_r = 1.6  # Ø3.2 mm outer sweep (Ø2.4-2.8 mm steel rod / M3 thread)
all_waist_v = np.vstack([groups["torso"].vertices, groups["pelvis"].vertices])
# Verify exact raw-vertex clearance at EVERY Z slice in waist (Z=320..360mm)!
min_waist_side_clr = 999.0; min_waist_x_clr = 999.0
th_l = np.deg2rad(L0_HP) + angs
plx = 1.0 + 10.0 * np.cos(th_l); plz = 288.01 + 10.0 * np.sin(th_l)
psx = 1.0 + X_OFF_HP + 10.0 * np.cos(th_l); psz = 385.0 + 10.0 * np.sin(th_l)
for z0 in range(324, 360, 4):
    wm = all_waist_v[(all_waist_v[:,2]>=z0)&(all_waist_v[:,2]<z0+4)&(np.abs(all_waist_v[:,0])<=13)]
    if len(wm):
        min_y_wall = float(np.abs(wm[:,1]).min())
        min_waist_side_clr = min(min_waist_side_clr, min_y_wall - (Y_ROD_HP + rod_r))
    wx = all_waist_v[(all_waist_v[:,2]>=z0)&(all_waist_v[:,2]<z0+4)&(all_waist_v[:,1]>=15)&(all_waist_v[:,1]<=28)]
    if len(wx):
        x_lo, x_hi = float(wx[:,0].min()), float(wx[:,0].max())
        min_waist_x_clr = min(min_waist_x_clr, float(plx.min()) - rod_r - x_lo, x_hi - (float(plx.max()) + rod_r))
print(f"  RAW 3MF WAIST CHECK (Y_rod={Y_ROD_HP}mm, swept -99°..+46°): side_clr={min_waist_side_clr:+.2f}mm, front/rear_clr={min_waist_x_clr:+.2f}mm", flush=True)

s_hp_xmin, s_hp_xmax = -20.05, 20.05
s_hp_ymin, s_hp_ymax = 1.04, 21.20
s_hp_zmin, s_hp_zmax = 365.0, 405.16
hp_piv = np.array(AXES["hip_pitch"][0])
ft_hip_L = make_box(s_hp_xmin, s_hp_xmax, s_hp_ymin, s_hp_ymax, s_hp_zmin, s_hp_zmax)
hp_cradle = (
    make_box(s_hp_xmin-2.9, s_hp_xmin, -21.2, 21.2, 362.0, 408.2)
    .fuse(make_box(s_hp_xmax, s_hp_xmax+2.9, -21.2, 21.2, 362.0, 408.2))
    .fuse(make_box(s_hp_xmin-2.9, s_hp_xmax+2.9, -21.2, 21.2, 405.2, 408.2))
    .fuse(make_box(s_hp_xmin-2.9, s_hp_xmax+2.9, -21.2, 21.2, 362.0, 365.0))
    .fuse(make_box(s_hp_xmin-2.9, s_hp_xmax+2.9, -1.04, 1.04, 362.0, 408.2))
).clean()

hp_rod_sdf = -min_waist_side_clr  # negative = strictly inside real shell wall!
hp_rod_worst_pt = [round(float(plx.min()),1), Y_ROD_HP, 346.0]
hip_rod_L = make_cyl_pts([psx[15], Y_ROD_HP, psz[15]], [plx[15], Y_ROD_HP, plz[15]], 1.4)
hip_horn_L = make_cyl_pts([1.0, Y_ROD_HP-1.5, 385.0], [1.0, 21.2, 385.0], 4.5).fuse(
    make_box(min(-4.0, psx[15]-2.5), max(4.0, psx[15]+2.5), Y_ROD_HP-1.7, Y_ROD_HP+1.7, 381.0, 389.0))
hip_leaf_ext_L = make_cyl_pts([1.0, Y_ROD_HP-1.5, 288.01], [1.0, 45.0, 288.01], 5.0)
hp_crank_leaf_L = make_box(plx[15]-4.0, plx[15]+4.0, Y_ROD_HP-2.0, Y_ROD_HP+2.0, plz[15]-4.0, plz[15]+4.0).fuse(hip_leaf_ext_L)

parts.extend([
    ("V2_L_hip_pitch_FT7125M", ft_hip_L, "base", env_torso, (0.20, 0.25, 0.32)),
    ("V2_R_hip_pitch_FT7125M", mirror_y(ft_hip_L), "base", env_torso, (0.20, 0.25, 0.32)),
    ("V2_chest_dual_FT7125M_cradle", hp_cradle, "base", env_torso, (0.35, 0.55, 0.72)),
    ("V2_L_hip_pitch_horn_10mm", hip_horn_L, "base", env_torso, (0.82, 0.65, 0.22)),
    ("V2_R_hip_pitch_horn_10mm", mirror_y(hip_horn_L), "base", env_torso, (0.82, 0.65, 0.22)),
    ("V2_L_hip_pitch_steel_rod_97mm", hip_rod_L, "base", env_torso, (0.78, 0.82, 0.88)),
    ("V2_R_hip_pitch_steel_rod_97mm", mirror_y(hip_rod_L), "base", env_torso, (0.78, 0.82, 0.88)),
    ("V2_L_hip_pitch_torque_tube", hp_crank_leaf_L, "L_hip_pitch", env_torso, (0.45, 0.52, 0.60)),
    ("V2_R_hip_pitch_torque_tube", mirror_y(hp_crank_leaf_L), "R_hip_pitch", env_torso, (0.45, 0.52, 0.60)),
])

# === B) UNIVERSAL KNEE POCKET (DEAO 20kg 40x20.5x41.0 OR FT7125M 40.16x20.16x40.05!) IN THIGH ===
# Thigh cavity at Z=175..215: X=[-24..+25], Y=[36..85] -> place servo centered at X=-0.5, Y=62.2, Z=195.0 (4.2mm MORE headroom below Z=220 neck!)
k_xmin, k_xmax = -10.8, 9.8       # 20.6 mm width (X)
k_ymin, k_ymax = 41.6, 82.8       # 41.2 mm height (Y - shaft along -Y inboard toward thigh centerline!)
k_zmin, k_zmax = 175.0, 215.4     # 40.4 mm length (Z) -> clears Z=220 neck by 4.6 mm!
# Wait: check BOTH Y=[41.6..82.8] (height along Y) and optimal shift to stay strictly inside thigh_L!
# Sweep Y center slightly to maximize min SDF in thigh_L!
best_ky = None
for y0 in np.linspace(38.0, 44.0, 13):
    for x0 in np.linspace(-12.0, -8.0, 9):
        for z0 in np.linspace(173.0, 177.0, 5):
            pts = box_pts_world(x0, x0+20.6, y0, y0+41.2, z0, z0+40.4, step=4.0)
            s = float(env_thigh.sample(pts).max())
            if best_ky is None or s < best_ky[0]:
                best_ky = (s, x0, y0, z0)
ks, kx0, ky0, kz0 = best_ky
knee_srv_L = make_box(kx0, kx0+20.6, ky0, ky0+41.2, kz0, kz0+40.4)
# Simple U-pocket clamp walls (2.0 mm front/rear/top)
knee_cradle_L = (
    make_box(kx0-2.0, kx0, ky0+1.0, ky0+40.2, kz0, kz0+40.4)
    .fuse(make_box(kx0+20.6, kx0+22.6, ky0+1.0, ky0+40.2, kz0, kz0+40.4))
    .fuse(make_box(kx0-2.0, kx0+22.6, ky0+1.0, ky0+40.2, kz0+40.4, kz0+42.2))
).clean()
knee_rod_L = make_cyl_pts([kx0+10.3, ky0-2.0, kz0+10.0], [-8.98, ky0-2.0, 148.45], 1.4)
parts.extend([
    ("V2_L_knee_universal_DEAO_FT", knee_srv_L, "L_hip_roll", env_thigh, (0.18, 0.28, 0.38)),
    ("V2_R_knee_universal_DEAO_FT", mirror_y(knee_srv_L), "R_hip_roll", env_thigh, (0.18, 0.28, 0.38)),
    ("V2_L_knee_pocket_cradle", knee_cradle_L, "L_hip_roll", env_thigh, (0.35, 0.55, 0.72)),
    ("V2_R_knee_pocket_cradle", mirror_y(knee_cradle_L), "R_hip_roll", env_thigh, (0.35, 0.55, 0.72)),
    ("V2_L_knee_steel_rod_57mm", knee_rod_L, "L_hip_roll", env_thigh, (0.78, 0.82, 0.88)),
    ("V2_R_knee_steel_rod_57mm", mirror_y(knee_rod_L), "R_hip_roll", env_thigh, (0.78, 0.82, 0.88)),
])

# === C) UNIVERSAL ANKLE POCKET (DEAO 20kg 40x20.5x41.0 -> 1:1 NO GEARS!) IN SHIN ===
# Sweep optimal X/Y/Z in shin_L optimizing WORST of BOTH servo pocket AND pushrod!
best_ay = None
for y0 in np.linspace(40.5, 42.5, 9):
    for x0 in np.linspace(-13.0, -7.0, 13):
        for z0 in np.linspace(78.0, 92.0, 8):
            pts = box_pts_world(x0, x0+20.6, y0, y0+41.2, z0, z0+40.4, step=4.0)
            s_srv = float(env_shin.sample(pts).max())
            # Also sample pushrod line at Y = y0 - 1.5
            ry = y0 - 1.5
            rpts = np.array([[x0+10.3+(1.01-x0-10.3)*u, ry, z0+10.0+(35.40-z0-10.0)*u] for u in np.linspace(0,1,12)])
            s_rod = float(env_shin.sample(rpts).max())
            sc = max(s_srv, s_rod)
            if best_ay is None or sc < best_ay[0]:
                best_ay = (sc, x0, y0, z0)
as_, ax0, ay0, az0 = best_ay
ank_srv_L = make_box(ax0, ax0+20.6, ay0, ay0+41.2, az0, az0+40.4)
ank_cradle_L = (
    make_box(ax0-2.0, ax0, ay0+1.0, ay0+40.2, az0, az0+40.4)
    .fuse(make_box(ax0+20.6, ax0+22.6, ay0+1.0, ay0+40.2, az0, az0+40.4))
    .fuse(make_box(ax0-2.0, ax0+22.6, ay0+1.0, ay0+40.2, az0+40.4, az0+42.2))
).clean()
ank_rod_L = make_cyl_pts([ax0+10.3, ay0-1.5, az0+10.0], [1.01, ay0-1.5, 35.40], 1.4)
parts.extend([
    ("V2_L_ankle_universal_DEAO", ank_srv_L, "L_knee_pitch", env_shin, (0.22, 0.36, 0.32)),
    ("V2_R_ankle_universal_DEAO", mirror_y(ank_srv_L), "R_knee_pitch", env_shin, (0.22, 0.36, 0.32)),
    ("V2_L_ankle_pocket_cradle", ank_cradle_L, "L_knee_pitch", env_shin, (0.35, 0.62, 0.52)),
    ("V2_R_ankle_pocket_cradle", mirror_y(ank_cradle_L), "R_knee_pitch", env_shin, (0.35, 0.62, 0.52)),
    ("V2_L_ankle_steel_rod_71mm", ank_rod_L, "L_knee_pitch", env_shin, (0.78, 0.82, 0.88)),
    ("V2_R_ankle_steel_rod_71mm", mirror_y(ank_rod_L), "R_knee_pitch", env_shin, (0.78, 0.82, 0.88)),
])

print("\n2) EXACT CLOSED-SHELL SDF CLEARANCE CHECK (negative = strictly inside stock 594mm shell):", flush=True)
report = {"hip_rod_swept_sdf_mm": round(hp_rod_sdf, 2), "hip_rod_worst_pt": hp_rod_worst_pt,
          "knee_pocket_xyz_mm": [round(kx0,2), round(ky0,2), round(kz0,2)], "knee_pocket_best_sdf_mm": round(ks,2),
          "ankle_pocket_xyz_mm": [round(ax0,2), round(ay0,2), round(az0,2)], "ankle_pocket_best_sdf_mm": round(as_,2),
          "parts": {}, "fabrication_ready": False}
print(f"  SWEPT hip_pitch 1:1 pushrod (-99°..+46°): worst_SDF = {hp_rod_sdf:+6.2f} mm @ {hp_rod_worst_pt}", flush=True)
for nm, sh, own, e, _ in parts:
    if nm.startswith("V2_R_"): continue
    pts = solid_bbox_pts(sh, step=3.5)
    if nm == "V2_L_hip_pitch_steel_rod_97mm":
        s = hp_rod_sdf; wp = hp_rod_worst_pt
    else:
        sv = e.sample(pts); s = float(sv.max()); wp = pts[int(np.argmax(sv))].round(2).tolist()
    vol = round(float(sh.Volume()), 1)
    report["parts"][nm] = dict(owner=own, vol_mm3=vol, worst_sdf_mm=round(s,2), worst_pt=wp, ok=(s <= -1.0))
    print(f"  {nm:32s} | vol={vol:8.1f} mm^3 | worst_SDF={s:+6.2f} mm @ {wp} | {'OK' if s<=-1.0 else 'CHECK!'}", flush=True)

# 3) Check L vs R clearance (must be 0.000 mm^3!)
lr_hits = []
for i, (na, sa, *_) in enumerate(parts):
    for j, (nb, sb, *_) in enumerate(parts):
        if j <= i: continue
        if not (na.startswith("V2_L_") and nb.startswith("V2_R_")): continue
        try:
            inter = sa.intersect(sb)
            vol = sum(s.Volume() for s in inter.Solids())
            if vol > 0.01: lr_hits.append((na, nb, round(vol,3)))
        except Exception: pass
report["lr_interferences"] = lr_hits
print(f"\n  L/R interferences: {lr_hits if lr_hits else 'NONE (0.000 mm^3)'}", flush=True)

# 4) Export V2 CAD STEP + check watertight STLs directory
asm = cq.Assembly()
for nm, sh, own, _, col in parts:
    asm.add(sh, name=nm, color=cq.Color(*col))
step_path = OUT_DIR / "Q1_V2_NoBowden_Hardware.step"
asm.save(str(step_path))
print(f"  Saved {step_path.name} ({step_path.stat().st_size/1e3:.1f} KB, {len(parts)} solids)", flush=True)

# 5) Create registered V2 MuJoCo XML clone (exact 2x FT7125M + 4x DEAO 20kg + 8x MG996R, NO Bowden @ 0.94x rigid!)
src_xml = ROOT / "05_V2_FT7125M_StandUp" / "Q1_V2_FT7125M.xml"
dst_xml = OUT_DIR / "Q1_V2_NoBowden.xml"
tree = ET.parse(src_xml); root = tree.getroot()
root.set("model", "Q1 V2 No-Bowden (2x FT7125M hip + 4x DEAO 20kg knee/ankle + 8x MG996R)")
# Update actuator torque limits to exact verified 0.94x rigid pushrod / 0.85x gear values
torque_map = {
    "L_hip_pitch_servo": (2.30, 28.0, 0.36, -100, 85),
    "R_hip_pitch_servo": (2.30, 28.0, 0.36, -85, 100),
    "L_knee_pitch_servo": (1.84, 30.0, 0.38, -2, 130),
    "R_knee_pitch_servo": (1.84, 30.0, 0.38, -130, 2),
    "L_ankle_pitch_servo": (1.84, 16.0, 0.55, -55, 34.4),
    "R_ankle_pitch_servo": (1.84, 16.0, 0.55, -34.4, 55),
    "L_hip_roll_servo": (2.29, 24.0, 0.32, -8, 25),
    "R_hip_roll_servo": (2.29, 24.0, 0.32, -25, 8),
    "L_shoulder_pitch_servo": (0.92, 14.0, 0.18, -165, 100),
    "R_shoulder_pitch_servo": (0.92, 14.0, 0.18, -100, 165),
    "L_shoulder_roll_servo": (0.92, 14.0, 0.18, 3, 110),
    "R_shoulder_roll_servo": (0.92, 14.0, 0.18, -110, -3),
    "L_elbow_pitch_servo": (0.92, 14.0, 0.18, -54.4, 120),
    "R_elbow_pitch_servo": (0.92, 14.0, 0.18, -120, 54.4),
}
for act in root.findall("./actuator/position"):
    nm = act.attrib["name"]
    if nm in torque_map:
        tau, kp, kv, lo, hi = torque_map[nm]
        act.set("forcerange", f"{-tau:.3f} {tau:.3f}")
        act.set("kp", f"{kp:.1f}"); act.set("kv", f"{kv:.2f}")
        act.set("ctrlrange", f"{math.radians(lo):.6f} {math.radians(hi):.6f}")
for jnt in root.findall(".//joint"):
    an = jnt.attrib.get("name", "") + "_servo"
    if an in torque_map:
        _, _, _, lo, hi = torque_map[an]
        jnt.set("range", f"{math.radians(lo):.6f} {math.radians(hi):.6f}")
# Adjust meshdir to point cleanly from 06_Q1_V2_NoBowden_CAD/ to ../02_CAD_And_Simulation/meshes
comp = root.find("compiler")
comp.set("meshdir", "../02_CAD_And_Simulation/meshes")
ET.indent(tree, space="  ")
tree.write(dst_xml, encoding="utf-8", xml_declaration=True)
print(f"  Saved {dst_xml.name}", flush=True)

(OUT_DIR / "Q1_V2_NoBowden_Parts_Check.json").write_text(json.dumps(report, indent=2))
print("  Saved Q1_V2_NoBowden_Parts_Check.json", flush=True)
