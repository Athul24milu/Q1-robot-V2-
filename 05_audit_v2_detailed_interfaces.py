"""Audit exact 3D kinematics, V1 torso/chest/leg hardware collisions, and uncut mounting-ear fits
for Q1 V2 No-Bowden (2x FT7125M hip + 4x DEAO 20kg knee/ankle, Rs.6,596)."""
import json, math, sys
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from mujoco_xml_builder import AXES
from stock_shell_envelope import load_shell_groups, build_envelope
from remote_servo_transmissions import REMOTE_LAYOUT

print("=== 1) V1 REMOTE LAYOUT ===")
for k, v in REMOTE_LAYOUT.items():
    print(f"  {k:14s}: origin={v['origin_mm']} mode={v['drive_mode']}")

print("\n=== 2) V1 TORSO/CHEST/PELVIS/LEG BODIES IN Q1_MuJoCo_Model.xml ===")
xml_path = ROOT / "02_CAD_And_Simulation" / "Q1_MuJoCo_Model.xml"
tree = ET.parse(xml_path)
for body in tree.iter("body"):
    nm = body.attrib.get("name", "")
    if any(k in nm for k in ["base", "torso", "pelvis", "hip", "thigh", "shin", "knee", "ankle", "elbow"]):
        pos = body.attrib.get("pos", "")
        geoms = len(body.findall("geom"))
        print(f"  body {nm:22s} pos={pos} geoms={geoms}")

print("\n=== 3) V1 HARDWARE JSON BOUNDING BOXES (chest/elbow/hip_roll/rear_screen) ===")
jsons = sorted((ROOT / "02_CAD_And_Simulation").glob("*.json"))
for j in jsons:
    print(f"  {j.name} ({j.stat().st_size} B)")

# Check Q1_CAD_Report or similar
for nm in ("Q1_Build_Report.json", "Q1_Robot_CAD_Report.json", "Q1_Prototype_Report.json"):
    jp = ROOT / "02_CAD_And_Simulation" / nm
    if jp.exists():
        d = json.loads(jp.read_text())
        print(f"  Keys in {nm}: {list(d.keys())[:15]}")

print("\n=== 4) TRUE 3D KINEMATICS OF 20°-TILTED HIP_PITCH AXIS ===")
u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
print(f"  hip_pitch pivot={p_hp.round(3)}, axis={u_hp.round(5)} (tilt={math.degrees(math.acos(u_hp[1])):.2f}°)")
# Check true hip_pitch axis crossing Y=19.5 vs Y=44.99
for y_target in (44.9926, 30.0, 24.0, 21.0, 19.5, 18.0):
    s = (y_target - p_hp[1]) / u_hp[1]
    pt = p_hp + s * u_hp
    print(f"  Along true hip_pitch axis @ Y={y_target:5.1f}mm -> ({pt[0]:+6.2f}, {pt[1]:+6.2f}, {pt[2]:+6.2f}) mm")

# Check ball-link cone misalignment for:
# (a) horizontal (0,1,0) servo at (1.0, 19.5, 385.0)
# (b) 20°-tilted servo matching u_hp (pure planar 2D four-bar!)
r = 10.0
ex = np.array([1.0, 0.0, 0.0])
ez_hp = np.cross(ex, u_hp)
p_leaf_0 = p_hp + ((19.5 - p_hp[1]) / u_hp[1]) * u_hp
p_srv_h = np.array([1.0, 19.5, 385.0])
angs = np.deg2rad(np.linspace(-99, 46, 80))
max_mis_h, max_mis_hw, ls = 0.0, 0.0, []
for a in angs:
    th = np.deg2rad(-155.0) + a
    pl = p_leaf_0 + r * (math.cos(th)*ex + math.sin(th)*ez_hp)
    ps = p_srv_h + r * np.array([math.cos(th), 0.0, math.sin(th)])
    rod = pl - ps; L = float(np.linalg.norm(rod)); ls.append(L); rod /= L
    ang_s = abs(math.degrees(math.asin(np.clip(np.dot(rod, [0,1,0]), -1, 1))))
    ang_l = abs(math.degrees(math.asin(np.clip(np.dot(rod, u_hp), -1, 1))))
    m = max(ang_s, ang_l)
    max_mis_h = max(max_mis_h, m)
    if -32 <= math.degrees(a) <= 10: max_mis_hw = max(max_mis_hw, m)
print(f"  Horizontal servo -> rod ball-link misalignment: walk={max_mis_hw:.2f}°, full={max_mis_h:.2f}°, rod L=[{min(ls):.2f},{max(ls):.2f}] (Δ={max(ls)-min(ls):.2f}mm)")

# Note: If servo shaft is tilted by 20° to match u_hp, what is the line perpendicular to u_hp?
# Pick point p_srv_t = p_leaf_0 + d_perp * ez_hp (EXACTLY in the plane perpendicular to u_hp!)
# WAIT: Check ez_hp!
print(f"  ez_hp = {ez_hp.round(5)} (check dot with u_hp = {np.dot(ez_hp, u_hp):.2e})")
for d_perp in (75.0, 80.0, 85.0, 90.0):
    ps = p_leaf_0 + d_perp * ez_hp
    print(f"  If tilted 20° matching u_hp, d_perp={d_perp:.0f}mm -> srv_shaft_center=({ps[0]:+5.1f}, {ps[1]:+5.1f}, {ps[2]:+5.1f}) mm")
print("  (WAIT: if ez_hp has negative Z, check sign! Try -ez_hp!)")
ez_up = -ez_hp
for d_perp in (75.0, 80.0, 85.0, 90.0):
    ps = p_leaf_0 + d_perp * ez_up
    print(f"  Along +Z side (-ez_hp), d_perp={d_perp:.0f}mm -> srv_shaft_center=({ps[0]:+5.1f}, {ps[1]:+5.1f}, {ps[2]:+5.1f}) mm")

print("\n=== 5) UNCUT SERVO EAR ENVELOPE TEST (55.0 x 20.6 x 41.2 mm) IN CHEST, THIGH, SHIN ===")
groups = load_shell_groups()
base_keys = [k for k in groups if not k.endswith(("_L", "_R"))]
env_torso = build_envelope({k: groups[k] for k in base_keys + ["hip_pitch_L", "hip_pitch_R"]}, pitch=1.0)
env_thigh = build_envelope({"thigh_L": groups["thigh_L"]}, pitch=0.75)
env_shin  = build_envelope({"shin_L":  groups["shin_L"]},  pitch=0.75)

def box_pts(xmin, xmax, ymin, ymax, zmin, zmax, step=3.5):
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

# Check thigh_L uncut ears (55.0mm along Z, 40.4mm body + 7.3mm ear each end = 55.0mm total!)
best_kt = None
for y0 in np.linspace(38.0, 44.0, 13):
    for x0 in np.linspace(-13.0, -7.0, 13):
        for z0 in np.linspace(166.0, 174.0, 9):
            # body: z0+7.3..z0+47.7 (40.4mm), full ear span: z0..z0+55.0
            pb = box_pts(x0, x0+20.6, y0, y0+41.2, z0+7.3, z0+47.7)
            pe = box_pts(x0, x0+20.6, y0+27.0, y0+33.0, z0, z0+55.0)
            s = max(float(env_thigh.sample(pb).max()), float(env_thigh.sample(pe).max()))
            if best_kt is None or s < best_kt[0]:
                best_kt = (s, x0, y0, z0)
print(f"  THIGH_L uncut 55mm-ear DEAO/FT (shaft along -Y): worst_SDF={best_kt[0]:+6.2f}mm @ x0={best_kt[1]:.1f}, y0={best_kt[2]:.1f}, z0={best_kt[3]:.1f} (Z=[{best_kt[3]:.1f},{best_kt[3]+55:.1f}], spline Z={best_kt[3]+7.3+10.0:.1f})")

# Check shin_L uncut ears (55.0mm along Z)
best_at = None
for y0 in np.linspace(39.0, 44.0, 11):
    for x0 in np.linspace(-14.0, -6.0, 17):
        for z0 in np.linspace(68.0, 88.0, 11):
            pb = box_pts(x0, x0+20.6, y0, y0+41.2, z0+7.3, z0+47.7)
            pe = box_pts(x0, x0+20.6, y0+27.0, y0+33.0, z0, z0+55.0)
            s = max(float(env_shin.sample(pb).max()), float(env_shin.sample(pe).max()))
            if best_at is None or s < best_at[0]:
                best_at = (s, x0, y0, z0)
print(f"  SHIN_L  uncut 55mm-ear DEAO/FT (shaft along -Y): worst_SDF={best_at[0]:+6.2f}mm @ x0={best_at[1]:.1f}, y0={best_at[2]:.1f}, z0={best_at[3]:.1f} (Z=[{best_at[3]:.1f},{best_at[3]+55:.1f}], spline Z={best_at[3]+7.3+10.0:.1f})")

# Check chest 2x FT7125M uncut ears (55.0mm along X or Z!)
# Option 1: Horizontal (0,1,0) ears along X (X=-27.5..+27.5, Y=1.0..21.2, Z=364..406)
pb = box_pts(-20.2, 20.2, 1.0, 21.6, 365.0, 405.4)
pe = box_pts(-27.5, 27.5, 1.0, 6.0, 365.0, 405.4) # ears near top face
# Wait! ears are near OUTPUT SHAFT face (Y ~ 10-14 mm from bottom, i.e. 27mm from bottom = Y=13..18mm if shaft at Y=21.2, or Y=8..13 if bottom at Y=1.0)
pe_top = box_pts(-27.5, 27.5, 13.0, 17.5, 365.0, 405.4) # wait, shaft is along Y so ears span X=-27.5..+27.5, thickness along Y (41.2mm dim!), height along Z (20.6mm!)
# CAREFUL! Servo body is L=40.2 (ears extend to 55.0), W=20.2, H=40.1 (shaft exits +H face!)
# If shaft exits +Y (Y=21.2) or -Y (Y=1.0): L=40.2/55.0 is along X (or Z), W=20.2 is along Z (or X), H=40.1 is along Y (NO! Y=[1..21.2] is only 20.2mm wide!!).
print("\n  WAIT A SECOND! CHECK SERVO ORIENTATION BUG IN 04_build_v2_cad_assembly.py!!")
print("  FT7125M body = 40.16 (L, ears->55.0) x 20.16 (W) x 40.05 (H, shaft axis!).")
print("  In chest Y=[1.04..21.20] is ONLY 20.16mm wide -> THAT MEANS H=40.05mm WAS NOT ALONG Y!!")
print("  So shaft MUST exit along Y -> H=40.05mm MUST span Y! Two FT7125M back-to-back along Y = 80.1mm!!")
print("  WHOA! GOOD CATCH! Checking chest Y width at Z=375..425:")
v_t = groups["torso"].vertices
for z0 in range(365, 435, 10):
    m = v_t[(v_t[:,2]>=z0)&(v_t[:,2]<z0+10)]
    if len(m):
        print(f"    torso Z[{z0},{z0+10}): X=[{m[:,0].min():+6.1f},{m[:,0].max():+6.1f}] ({m[:,0].max()-m[:,0].min():.1f}mm), Y=[{m[:,1].min():+6.1f},{m[:,1].max():+6.1f}] ({m[:,1].max()-m[:,1].min():.1f}mm)")
