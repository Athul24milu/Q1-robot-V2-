"""Check exact V2 hip_roll cavity (pelvis + hip_pitch_L + thigh_L) & servo + 625ZZ clearances
and inspect what V1__brass_base / elbow bowden / hip_roll_bridge_monolith actually are."""
import sys, math
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

p_hp, u_hp = np.array(AXES["hip_pitch"][0], float), np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hr = np.array(AXES["hip_roll"][0], float)
print("p_hp:", np.round(p_hp, 2).tolist(), "u_hp:", np.round(u_hp, 4).tolist())
print("p_hr:", np.round(p_hr, 2).tolist())
print("p_tube_out (@Y=26.2):", np.round(p_hp + ((26.2 - p_hp[1]) / u_hp[1]) * u_hp, 2).tolist())

# Test sleek earless MG996R/DEAO orientation inside hip_pitch_L/thigh_L:
# Option 1: Servo FIXED on pelvis yoke, spline facing +X at p_hr, X_body in [-22..+18] (wait: body length along Z = 40.4 -> Z=[258.3-30.2 .. 258.3+10.2] = [228.1..268.5]!)
#   Wait! Standard MG996R / DEAO 20kg: length=40.4, width=20.2, height=36.5-40.4, spline=10.2 from short end!
#   Putting spline on +X axis -> length (40.4) is along Z (vertical!) OR along Y (lateral!)
#   Check Option 1A: length (40.4) along Z (SHORT-END UP -> Z=[228.1..268.5]), width (20.2) along Y ([50.1..70.3]), height (40.1) along X ([X_spl-40.1 .. X_spl])!
#   Check Option 1B: length (40.4) along Y (Y=[50.0..90.4] -> TOO WIDE! No!)
#   So length MUST be along Z!
#   Compare X_spl = +19.5 (X_body=[-20.6..+19.5], Z=[228.1..268.5], Y=[50.1..70.3])
#        vs X_spl = +16.5 (X_body=[-23.6..+16.5] -> rear 625ZZ idler at X=-25.5? Check hpL/thL!)
groups = load_shell_groups()
def slice_xy(gnames, z):
    segs = []
    for gn in gnames:
        for p in groups[gn].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= z <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(z)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
    return np.vstack(segs).reshape(-1, 2) if segs else None

print("\n=== EXACT CAVITY AT Y=[48..72] (WHERE MG996R/DEAO BODY + 625ZZ SIT) ===")
for z in (220, 224, 228, 236, 244, 252, 258, 264, 270, 276, 282, 288, 294):
    s = slice_xy(["thigh_L", "hip_pitch_L"], z)
    if s is None: continue
    mid = s[(s[:,1] >= 50) & (s[:,1] <= 70)]
    ym = s[(s[:,0] >= -15) & (s[:,0] <= 17)]
    ms = f"X[{mid[:,0].min():+5.1f},{mid[:,0].max():+5.1f}]" if len(mid) else "(none)"
    ys = f"Y[{ym[:,1].min():+5.1f},{ym[:,1].max():+5.1f}]" if len(ys := ym) else "(none)"
    print(f"  Z={z:3d}: @midY(50..70) {ms:16s} | @midX(-15..17) {ys}")

print("\n=== CHECK HIP_PITCH_L + THIGH_L AT Y=[26..48] (NECK/YOKE ARM PATH FROM Y=26.2 TO SERVO!) ===")
for z in (250, 258, 268, 276, 284, 292, 298):
    s = slice_xy(["hip_pitch_L", "pelvis"], z)
    if s is None: continue
    nk = s[(s[:,1] >= 26) & (s[:,1] <= 50)]
    if len(nk):
        print(f"  Z={z:3d} @Y[26..50]: X[{nk[:,0].min():+5.1f},{nk[:,0].max():+5.1f}] Y[{nk[:,1].min():+5.1f},{nk[:,1].max():+5.1f}]")

# Check knee_carrier top (hr_tie_k) exact bounds
print("\n=== CHECK V2_L_knee_universal_carrier TOP (NO fastener_reliefs_k!) ===")
print("  kx0=-10.5..+10.6 (21.1 wide X), ky0+2..+34 = Y[43.2..75.2], Z_top=219.4!")
print("  Gap from servo bottom (Z=228.1) to knee_carrier top (Z=219.4) = 8.7 mm!")
print("  Gap from hip_roll axis (Z=258.3) to servo top (Z=268.5) = 10.2 mm!")
print("  -> Check OPTION 1A (servo X=[-20.6..+19.5], Z=[228.1..268.5], Y=[50.1..70.3]):")
print("     Front horn face @ X=+20.5..+22.5 -> thigh_L@Z258 is X<=+31.3 (+8.8mm!), hpL is X<=+23.0 (+0.5mm!)")
print("     Wait! Rear idler 625ZZ @ X=-24.0..-19.0? NO, hpL is X>=-21.0! -> Put servo @ X=[-17.5..+22.6]? NO, hpL X<=+23!")
print("     OH!! Check INVERTED/SHORTER X: servo length=40.4 along Z, height=40.1 along X = TOTAL 40.1 mm!")
print("     Inside hpL X[-21.0..+23.0] = 44.0 mm total width -> ONLY 3.9 mm left across BOTH X sides!!")
print("     -> OPTION 2: MOUNT SERVO ROTATED 180° (INVERTED? NO, SAME X=40.1!) OR")
print("     -> OPTION 3: SERVO AXIS PARALLEL TO X, *Z-SHORT* LOW-PROFILE OR 40.1 mm + OPEN REAR BEARING!")
print("     Wait: check hpL X-width right at Z=258 vs thigh_L X-width!")
for gn in ("hip_pitch_L", "thigh_L"):
    s = slice_xy([gn], 258.3)
    if s is not None:
        m = s[(s[:,1] >= 50) & (s[:,1] <= 70)]
        print(f"  {gn:12s} @Z=258.3, Y[50..70]: X[{m[:,0].min():+5.1f},{m[:,0].max():+5.1f}] (span={m[:,0].max()-m[:,0].min():.1f} mm)")

print("\n=== CHECK OPTION 4: SERVO INSIDE UPPER THIGH (ROTATING WITH HIP_ROLL, FIXED YOKE ON PELVIS!) ===")
print("  At Z=228..268, thigh_L spans X[-29.3..+31.3] = 60.6 mm!! (NOT 44 mm like hpL!!)")
for z in (224, 232, 240, 250, 258, 266):
    s = slice_xy(["thigh_L"], z)
    if s is not None:
        m = s[(s[:,1] >= 50) & (s[:,1] <= 70)]
        if len(m):
            print(f"  thigh_L @Z={z:3d}, Y[50..70]: X[{m[:,0].min():+5.1f},{m[:,0].max():+5.1f}] (span={m[:,0].max()-m[:,0].min():.1f} mm)")
print("\n=== CHECK SERVO HEIGHT (X): 38.5mm vs 40.4mm AND CHECK Y[50..70] AT X=-24..+24 ===")
print("  If servo sits at X=[-19.0..+21.1], front horn @ X=+21.5..+23.5 (2.0mm ear), rear pivot bolt @ X=-20.5..-25.5 (inside thigh_L -29.3!)")
print("  WAIT: V1 L_hip_roll_bearing was @ X[-23.7..-19.7] (4mm wide 623ZZ!) — INSIDE thigh_L (-29.3) AND right at hpL outer rim (-21.0)!")
print("  AND V1 L_hip_roll_horn_reference was @ X[+21.7..+23.2] — check hpL shell at Z=258.3 vs open thigh slot!")
