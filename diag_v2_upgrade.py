"""Check exact chest/waist/pelvis envelopes, PCA9685/UBEC bounds, V1 retained part clearances,
and max hip_roll angles in Walk 18 & 4/4 falls."""
import json, math, sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
OUT_DIR = ROOT / "06_Q1_V2_NoBowden_CAD"
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

print("=== 1) CHECK MAX HIP_ROLL USED IN WALK 18 & FALL RECOVERY ===")
for fn in ("V2_NOBOWDEN_SIM_VERIFICATION.json", "V2_NOBOWDEN_PRONE_WINNER.json"):
    p = OUT_DIR / fn
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        print(f"--- {fn} ({len(txt)} chars) ---")
        data = json.loads(txt)
        def walk(obj, path=""):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if "roll" in k.lower() or "hip" in k.lower() or "q_max" in k.lower() or "peak" in k.lower():
                        if isinstance(v, (int, float, str, list)) and len(str(v)) < 120:
                            print(f"  {path}.{k}: {v}")
                    if isinstance(v, (dict, list)):
                        walk(v, f"{path}.{k}")
            elif isinstance(obj, list) and len(obj) < 10:
                for i, v in enumerate(obj):
                    if isinstance(v, dict): walk(v, f"{path}[{i}]")
        walk(data)

print("\n=== 2) CHECK RAW TORSO / PELVIS / HIP_PITCH_L ENVELOPES (Z=275..430) ===")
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

for z in (276, 285, 294, 300, 305, 312, 320, 330, 340, 346, 355, 365, 375, 385, 395, 405, 415):
    s = slice_xy(["pelvis", "torso"], z)
    if s is None: continue
    pts = s.reshape(-1, 2)
    near_x = pts[(pts[:,0] >= -35) & (pts[:,0] <= 35)]
    if len(near_x):
        print(f"  Z={z:3d}: X[{near_x[:,0].min():+5.1f},{near_x[:,0].max():+5.1f}] | Y[{near_x[:,1].min():+5.1f},{near_x[:,1].max():+5.1f}]")

print("\n=== 3) CHECK EXACT FOOT / ANKLE / SHIN / THIGH SKIN AROUND 625ZZ (housing r=9.8..10.0) ===")
for lbl, gn, piv, zs in [
    ("knee_pitch", ["thigh_L", "shin_L"], AXES["knee_pitch"][0], [138, 141, 145, 148.5, 152, 155, 158]),
    ("ankle_pitch", ["shin_L", "ankle_L", "foot_L"], AXES["ankle_pitch"][0], [25, 28, 32, 35.4, 39, 42, 45]),
]:
    print(f"  [{lbl}] pivot={np.round(piv,2).tolist()}")
    for z in zs:
        s = slice_xy(gn, z)
        if s is None: continue
        pts = s.reshape(-1, 2)
        near = pts[(pts[:,0] >= piv[0]-12) & (pts[:,0] <= piv[0]+12)]
        if len(near):
            print(f"    Z={z:5.1f}: X[{near[:,0].min():+5.1f},{near[:,0].max():+5.1f}] Y[{near[:,1].min():+5.1f},{near[:,1].max():+5.1f}]")

print("\n=== 4) CHECK V1 RETAINED ELECTRONICS/HARDWARE STLs BOUNDING BOXES ===")
cad_dir = ROOT / "02_CAD_And_Simulation"
for f in sorted(cad_dir.glob("**/*.stl")):
    nm = f.stem
    if any(k in nm.lower() for k in ("pca", "ubec", "esp", "imu", "batt", "hip_roll", "foot_monolith", "waist", "pelvis", "elbow")):
        try:
            m = trimesh.load_mesh(f, process=False)
            b = m.bounds
            if b is not None:
                print(f"  {nm:36s}: X[{b[0,0]:+5.1f},{b[1,0]:+5.1f}] Y[{b[0,1]:+5.1f},{b[1,1]:+5.1f}] Z[{b[0,2]:+5.1f},{b[1,2]:+5.1f}]")
        except Exception:
            pass
print("\n=== 5) CHECK Q1_V2_NoBowden.xml JOINT LIMITS ===")
xml_p = OUT_DIR / "Q1_V2_NoBowden.xml"
for line in xml_p.read_text(encoding="utf-8").splitlines():
    if "joint" in line and "range=" in line:
        print(" ", line.strip()[:160])

print("\n=== 6) CHECK 08_audit_v1_vs_v2_full_assembly.py RETAINED LIST ===")
aud_p = OUT_DIR / "08_audit_v1_vs_v2_full_assembly.py"
if aud_p.exists():
    print(aud_p.read_text(encoding="utf-8")[:2200])
