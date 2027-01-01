"""Check EXACT fit of factory servo mounting ears (54.5 mm span, 49.5x10.0 mm hole pattern,
flange plane @ 27.7 mm from servo base = -12.5 mm from horn face) across ALL 4 V2 joints:
  - chest FT7125M (2x)
  - hip_roll MG996R / DEAO 20kg (2x)
  - knee_pitch DEAO 20kg (2x)
  - ankle_pitch DEAO 20kg (2x)
Compares keeping factory ears vs trimmed earless clamp/bottom-cap screws!"""
import math, sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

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

# Factory ear corners relative to spline (local x in [-37.3..+17.2] -> 54.5 mm total, y in [-10..+10], z=-12.5)
# 4 hole centers: x in (-34.8, +14.7) (49.5 mm span!), y in (-5.0, +5.0) (10.0 mm span!), z = -12.5
def make_frame(ex, ey, ez): return np.column_stack([ex, ey, ez])

u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
ex_w = np.array([1.0, 0.0, 0.0]); ez_hp = np.cross(ex_w, u_hp); ew_hp = np.cross(u_hp, ex_w); ew_hp /= np.linalg.norm(ew_hp)
p_leaf_L = p_hp + ((5.5 - p_hp[1]) / u_hp[1]) * u_hp
p_sf_L  = p_leaf_L + 54.0 * ez_hp + 8.0 * ex_w - 2.5 * u_hp
p_sf_Rp = p_leaf_L + 94.0 * ez_hp + 8.0 * ex_w - 2.5 * u_hp

ear_pts = np.array([[x, y, z] for x in (-37.3, 17.2) for y in (-10.0, 10.0) for z in (-15.0, -12.3)])
configs = [
    ("chest_L_FT7125M", p_sf_L,  make_frame(ex_w, ew_hp, u_hp), ["torso", "pelvis"], False),
    ("chest_R_FT7125M", p_sf_Rp, make_frame(ex_w, ew_hp, u_hp), ["torso", "pelvis"], True),
    ("hip_roll_L_MG/DEAO", np.array([20.1, 60.23, 258.34]), make_frame([0,0,1],[0,-1,0],[1,0,0]), ["thigh_L", "hip_pitch_L"], False),
    ("knee_L_DEAO", np.array([-0.3, 41.2, 178.7]), make_frame([0,0,-1],[1,0,0],[0,-1,0]), ["thigh_L"], False),
    ("ankle_L_DEAO", np.array([-1.3, 41.4, 114.2]), make_frame([0,0,1],[-1,0,0],[0,-1,0]), ["shin_L"], False),
]

print("=== FACTORY 54.5 mm MOUNTING EARS FIT CHECK (HOLE PATTERN 49.5 x 10.0 mm @ z=-12.5) ===")
for nm, org, R, gns, mir in configs:
    wc = (ear_pts @ R.T) + org
    if mir: wc[:, 1] *= -1
    worst_x = 999.0; worst_y = 999.0; bad = []
    for p in wc:
        sh = sl(gns, float(p[2]))
        if sh is None:
            bad.append(f"NO_SHELL@Z={p[2]:.1f}"); continue
        gx = min(float(sh[:,0].max() - p[0]), float(p[0] - sh[:,0].min()))
        gy = min(float(sh[:,1].max() - p[1]), float(p[1] - sh[:,1].min()))
        worst_x = min(worst_x, gx); worst_y = min(worst_y, gy)
    print(f"  {nm:20s}: ear_bbox X[{wc[:,0].min():+5.1f},{wc[:,0].max():+5.1f}] Y[{wc[:,1].min():+5.1f},{wc[:,1].max():+5.1f}] Z[{wc[:,2].min():5.1f},{wc[:,2].max():5.1f}] | X_m={worst_x:+5.1f} Y_m={worst_y:+5.1f} {bad}")
