"""1) Spot EVERY V1__ part inside Z=[265..385], Y=[-65..65] (especially anything looking like a cable coupler!).
2) Measure exact raw cavity of hip_pitch_L + upper thigh_L + pelvis (Z=210..308).
3) Measure ACTUAL peak hip_roll torque in Walk 18 (or check V1 hip_roll parts geometry)."""
import json, sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

print("=== 1) ALL V1__ PARTS IN Z=[265..385] (FROM GLB!) ===")
s = trimesh.load(D6 / "viewer" / "q1_v2_nobowden.glb")
# NOTE: glb is rotated to m Y-up: (x, y, z)_CAD_mm -> (x*0.001, z*0.001, -y*0.001)
# Invert: cad_x = gx*1000, cad_y = -gz*1000, cad_z = gy*1000
for nm, g in sorted(s.geometry.items()):
    if not nm.startswith("V1__"): continue
    if nm.startswith("V1__R_"): continue
    # Check scene transform bounds via raw bounds (trimesh Scene.geometry may already be world-space or local)
    b = g.bounds
    if b[1,2] > 265 and b[0,2] < 385 and max(abs(b[0,1]), abs(b[1,1])) < 75:
        print(f"  {nm:44s}: X[{b[0,0]:+5.1f},{b[1,0]:+5.1f}] Y[{b[0,1]:+5.1f},{b[1,1]:+5.1f}] Z[{b[0,2]:5.1f},{b[1,2]:5.1f}]")

print("\n=== 2) RAW SHELL CAVITY: hip_pitch_L + thigh_L + pelvis (Z=210..308) ===")
groups = load_shell_groups()
def sl(gnames, z):
    segs = []
    for gn in gnames:
        for p in groups[gn].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= z <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(z)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
    return np.vstack(segs).reshape(-1, 2) if segs else None

for z in (210, 219, 228, 238, 248, 258, 268, 276, 282, 288, 294, 300, 306):
    p_hp = sl(["hip_pitch_L"], z)
    p_th = sl(["thigh_L"], z)
    p_pe = sl(["pelvis"], z)
    parts = []
    if p_pe is not None: parts.append(f"pel X[{p_pe[:,0].min():+5.1f},{p_pe[:,0].max():+5.1f}] Y[{p_pe[:,1].min():+5.1f},{p_pe[:,1].max():+5.1f}]")
    if p_hp is not None: parts.append(f"hpL X[{p_hp[:,0].min():+5.1f},{p_hp[:,0].max():+5.1f}] Y[{p_hp[:,1].min():+5.1f},{p_hp[:,1].max():+5.1f}]")
    if p_th is not None: parts.append(f"thL X[{p_th[:,0].min():+5.1f},{p_th[:,0].max():+5.1f}] Y[{p_th[:,1].min():+5.1f},{p_th[:,1].max():+5.1f}]")
    print(f"  Z={z:3d}: " + " | ".join(parts))

print("\n=== 3) CHECK EXACT V1_KNEE/HIP_ROLL CONNECTION & TORQUE ===")
for fn in sorted(D6.glob("*hip_roll*")):
    print(" ", fn.name)
print("  hip_roll axis:", AXES["hip_roll"])
print("  hip_pitch axis:", AXES["hip_pitch"])
print("  Check V1_L_hip_roll_bridge_monolith & bowden strings in 02_CAD_And_Simulation:")
for p in sorted((ROOT / "02_CAD_And_Simulation").glob("*.py")):
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "hip_roll_bridge" in txt or "hip_roll" in txt and "bowden" in txt.lower():
        hits = [ln.strip() for ln in txt.splitlines() if "hip_roll" in ln and ("bridge" in ln or "ratio" in ln or "2.5" in ln or "bearing" in ln or "623" in ln or "625" in ln or "MG996" in ln or "torque" in ln.lower())][:6]
        if hits:
            print(f"  [{p.name}]:")
            for h in hits: print("   ", h[:140])
