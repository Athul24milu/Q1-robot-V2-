"""Measure exact space for the user's 3 pink-sketch structural upgrades:
1) Pink U-bridge across bottom of pelvis connecting L & R hip_pitch dual-625ZZ housings!
   Check pelvis floor Z=268..296, crank sweep min_Z/X/Y (-97°..+46°), and brass_base/cover_screw_base.
2) Pink 'Bearing should come here': check max Y_out for outboard 625ZZ along u_hp inside pelvis/hpL collar.
3) Pink triangular gusset on V2_L_hip_roll_pelvis_yoke: exact polygon inside hpL from Y_out+4.5 to Y=60.2, Z=272..300!"""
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

p_hp, u_hp = np.array(AXES["hip_pitch"][0], float), np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
ex_w = np.array([1.0, 0.0, 0.0])
ez_hp = np.cross(ex_w, u_hp)

print("=== 1) PELVIS FLOOR & U-BRIDGE CLEARANCE (Y=-25..+25, Z=266..298) ===")
for z in range(266, 300, 2):
    p = sl(["pelvis"], z)
    if p is None: continue
    mid = p[np.abs(p[:,1]) <= 18.0]
    if len(mid):
        print(f"  Z={z:3d} pelvis @|Y|<=18: X[{mid[:,0].min():+5.1f},{mid[:,0].max():+5.1f}] | full_Y[{p[:,1].min():+5.1f},{p[:,1].max():+5.1f}]")

print("\n=== 2) EXACT CRANK + SPOKE SWEEP LOWEST Z (-97°..+46°) ===")
p_leaf_L = p_hp + ((5.5 - p_hp[1]) / u_hp[1]) * u_hp
for nm, dp, th0_deg in (("L_hip", 54.0, 146.1), ("R_hip", 94.0, 149.6)):
    pts = []
    for q in range(-97, 47, 3):
        th = math.radians(th0_deg - q)
        off = 10.0 * (math.cos(th)*ex_w + math.sin(th)*ez_hp)
        pj = p_leaf_L + 2.5*u_hp + off
        ps = p_leaf_L + dp*ez_hp + 8.0*ex_w + 5.0*u_hp + off
        pts.extend([pj, pj + 0.1*(ps-pj), pj + 0.25*(ps-pj)])
    arr = np.array(pts)
    print(f"  {nm} crank/low-rod: X[{arr[:,0].min():+5.1f},{arr[:,0].max():+5.1f}] Y[{arr[:,1].min():+5.1f},{arr[:,1].max():+5.1f}] Z[{arr[:,2].min():5.1f},{arr[:,2].max():5.1f}]")
print(f"  Axis center p_leaf_L = {np.round(p_leaf_L,2).tolist()} -> r=14mm crank clr min_Z = {p_leaf_L[2]-14.0:.1f} mm!")

print("\n=== 3) OUTBOARD 625ZZ STATIONS ALONG u_hp (Y=20..40 mm) vs PELVIS & HIP_PITCH_L ===")
for yq in (20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40):
    pt = p_hp + ((yq - p_hp[1]) / u_hp[1]) * u_hp
    s_pel = sl(["pelvis"], pt[2])
    s_hp  = sl(["hip_pitch_L"], pt[2])
    pel_y = f"pelYmax={s_pel[:,1].max():+5.1f}" if s_pel is not None else "no_pel"
    hp_y  = f"hpY[{s_hp[:,1].min():+5.1f},{s_hp[:,1].max():+5.1f}]" if s_hp is not None else "no_hp"
    # Check pelvis X span near yq!
    pel_x = ""
    if s_pel is not None:
        m = s_pel[np.abs(s_pel[:,1]-yq) < 3.0]
        if len(m): pel_x = f"pelX[{m[:,0].min():+5.1f},{m[:,0].max():+5.1f}]"
    print(f"  Y={yq:2d}: pt=[{pt[0]:+5.1f},{pt[1]:5.1f},{pt[2]:5.1f}] | {pel_y:14s} {pel_x:16s} | {hp_y}")

print("\n=== 4) HIP_PITCH_L CROSS-SECTION AT Z=272..302 (FOR PINK TRIANGULAR GUSSET!) ===")
for z in range(272, 304, 3):
    s_hp = sl(["hip_pitch_L"], z)
    if s_hp is not None:
        print(f"  Z={z:3d} hpL: X[{s_hp[:,0].min():+5.1f},{s_hp[:,0].max():+5.1f}] Y[{s_hp[:,1].min():+5.1f},{s_hp[:,1].max():+5.1f}]")
