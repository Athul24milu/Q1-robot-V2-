import math, sys, numpy as np, trimesh
sys.path.insert(0, "02_CAD_And_Simulation")
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

k_piv = np.array(AXES["knee_pitch"][0], float)
a_piv = np.array(AXES["ankle_pitch"][0], float)
groups = load_shell_groups()
cache = {}

def y_clr(g, x, y, z):
    zi = int(round(z))
    if (g, zi) not in cache:
        segs = []
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= zi <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(zi)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
        cache[(g, zi)] = np.vstack(segs) if segs else None
    s = cache[(g, zi)]
    if s is None: return -99.0
    ys = [y0 + (0.5 if abs(x1-x0)<1e-9 else (x-x0)/(x1-x0))*(y1-y0) for (x0,y0),(x1,y1) in s if (x0<=x<=x1) or (x1<=x<=x0)]
    return -99.0 if not ys else min(y-min(ys), max(ys)-y)

print("=== ANKLE STEPPED-HORN CHECK (+-30 deg sweep!) ===")
for x0, z0 in [(-14.5, 82.0), (-14.0, 82.0), (-14.5, 85.0)]:
    y0 = 40.5
    sx, sz = x0 + 10.3, z0 + 10.2
    for deg0 in (0, 180):
        for cr in (10.5, 11.5, 12.5, 13.5):
            y_rod = 47.5
            worst_step, worst_rod, hit = 999.0, 999.0, False
            for d in (-30, 0, 30):
                ang = math.radians(deg0 + d)
                dx, dz = math.cos(ang), math.sin(ang)
                px = sx + cr * dx; pz = sz + cr * dz
                lx = a_piv[0] + cr * dx; lz = a_piv[2] + cr * dz
                for yy in (39.0, 42.0, 45.0, y_rod):
                    worst_step = min(worst_step, y_clr("shin_L", px, yy, pz))
                if (x0 - 2.0 <= px <= x0 + 20.6 + 2.0) and (z0 - 2.0 <= pz <= z0 + 40.4 + 2.0):
                    hit = True
                for t in np.linspace(0, 1, 25):
                    q = (1-t)*np.array([px, y_rod, pz]) + t*np.array([lx, y_rod, lz])
                    if q[2] >= 48.0:
                        worst_rod = min(worst_rod, y_clr("shin_L", q[0], q[1]-1.4, q[2]), y_clr("shin_L", q[0], q[1]+1.4, q[2]))
            if not hit and worst_step > 0.5 and worst_rod > 0.5:
                print(f"  WIN x0={x0} z0={z0} deg={deg0:3d} R={cr:4.1f} y_rod={y_rod}: step_clr={worst_step:+5.2f} rod_clr={worst_rod:+5.2f} | leafX0={a_piv[0]+cr*math.cos(math.radians(deg0)):+5.1f}")
            elif x0 == -14.5 and z0 == 82.0 and cr in (12.5, 13.5):
                print(f"  chk x0={x0} z0={z0} deg={deg0:3d} R={cr:4.1f}: hit={str(hit):5s} step={worst_step:+5.2f} rod={worst_rod:+5.2f}")

print("\n=== ANKLE CHECK AT Z=35..45 FOR Y_ROD = 47.5 ===")
for x_leaf in (-12.5, -11.5, -10.5, 11.5, 12.5, 13.5):
    c35 = y_clr("ankle_L", x_leaf, 47.5, 35)
    c40 = y_clr("shin_L", x_leaf, 47.5, 40)
    c45 = y_clr("shin_L", x_leaf, 47.5, 45)
    print(f"  x_leaf={x_leaf:+5.1f} Y=47.5: ank35={c35:+5.2f} sh40={c40:+5.2f} sh45={c45:+5.2f}")

print("\n=== KNEE X0=-10.5, Y0=41.2, Z0=178.0, R=10.0, DEG=20 (+-30 deg!) ===")
x0, y0, z0 = -10.5, 41.2, 178.0
sx, sz = x0 + 10.3, z0 + 10.2
worst_k = 999.0
for d in (-30, 0, 30):
    ang = math.radians(20 + d); dx, dz = math.cos(ang), math.sin(ang)
    p0 = np.array([sx + 10.0*dx, 39.6, sz + 10.0*dz])
    p1 = np.array([k_piv[0] + 10.0*dx, 39.6, k_piv[2] + 10.0*dz])
    for t in np.linspace(0, 1, 25):
        q = (1-t)*p0 + t*p1
        if q[2] >= 156:
            worst_k = min(worst_k, y_clr("thigh_L", q[0], q[1]-1.4, q[2]), y_clr("thigh_L", q[0], q[1]+1.4, q[2]))
    hc = y_clr("thigh_L", p0[0], p0[1]-1.0, p0[2])
    sc = y_clr("shin_L", p1[0], p1[1]-1.4, max(p1[2], 148))
    print(f"  d={d:+3d}: horn_clr={hc:+5.2f} p0={np.round(p0,1).tolist()} p1={np.round(p1,1).tolist()} shin_clr={sc:+5.2f}")
print(f"  KNEE worst_rod_thigh_clr={worst_k:+5.2f}")
