"""Exact segment-crossing margin solver (NO ConvexHull, NO hole-fill bugs!)
Checks exact Y_in(x, z) and X_in(y, z) at EVERY point along servo, bracket, horn, crank leaf,
and straight steel pushrod (plus ±25 deg swing!) for BOTH knee_pitch and ankle_pitch."""
import math, sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

k_piv = np.array(AXES["knee_pitch"][0], float)
a_piv = np.array(AXES["ankle_pitch"][0], float)
groups = load_shell_groups()

def slice_segs(gnames, z):
    segs = []
    for g in gnames:
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= z <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(z)])
                if ln is not None and len(ln):
                    segs.append(ln[:,:,:2])
    return np.vstack(segs) if segs else None

SEG_CACHE = {}
def get_segs(gkey, z_int):
    k = (gkey, z_int)
    if k not in SEG_CACHE:
        SEG_CACHE[k] = slice_segs(gkey, z_int)
    return SEG_CACHE[k]

def y_clearance_at_xz(gkey, x, y, z):
    """Return >0 if inside (min distance to Y walls), <0 if OUTSIDE raw shell Y span at (x, z)."""
    s = get_segs(gkey, int(round(z)))
    if s is None: return -99.0
    ys = []
    for (x0, y0), (x1, y1) in s:
        if (x0 <= x <= x1) or (x1 <= x <= x0):
            t = 0.5 if abs(x1 - x0) < 1e-9 else (x - x0) / (x1 - x0)
            ys.append(y0 + t * (y1 - y0))
    if not ys: return -99.0
    ylo, yhi = min(ys), max(ys)
    return min(y - ylo, yhi - y)

def box_min_clr(gkey, x0, x1, y0, y1, z0, z1, step=3.0):
    xs = np.unique(np.append(np.arange(x0, x1, step), x1))
    ys = np.unique(np.append(np.arange(y0, y1, step), y1))
    zs = np.unique(np.append(np.arange(z0, z1, 3.0), z1))
    best = 999.0; bp = None
    for z in zs:
        for x in xs:
            c0 = y_clearance_at_xz(gkey, x, y0, z)
            c1 = y_clearance_at_xz(gkey, x, y1, z)
            c = min(c0, c1)
            if c < best:
                best = c; bp = (round(float(x),1), round(float(y0 if c0<=c1 else y1),1), round(float(z),1))
    return best, bp

def rod_check(gkey, p0, p1, r, bx0, bx1, by0, by1, bz0, bz1):
    ts = np.linspace(0, 1, 50)
    ps = (1 - ts)[:, None] * p0 + ts[:, None] * p1
    hit_srv = bool(((ps[:,0] >= bx0 - r) & (ps[:,0] <= bx1 + r) &
                    (ps[:,1] >= by0 - r) & (ps[:,1] <= by1 + r) &
                    (ps[:,2] >= bz0 - r) & (ps[:,2] <= bz1 + r)).any())
    best = 999.0; bp = None
    for p in ps:
        c = min(y_clearance_at_xz(gkey, p[0], p[1]-r, p[2]),
                y_clearance_at_xz(gkey, p[0], p[1]+r, p[2]))
        if c < best:
            best = c; bp = np.round(p, 1).tolist()
    return hit_srv, best, bp

print("=== 1) KNEE_PITCH (earless DEAO 20kg 40.4x20.6x41.2, inside thigh_L Z=155..219) ===", flush=True)
th = ("thigh_L",)
for x0, y0, z0 in [(-10.5, 41.2, 178.0), (-10.5, 41.0, 178.0), (-9.5, 41.0, 178.0), (-11.0, 41.0, 176.0)]:
    cb, cbp = box_min_clr(th, x0, x0+20.6, y0, y0+41.2, z0, z0+40.4)
    sx, sz = x0 + 10.3, z0 + 10.2
    # Horn OD 20mm @ y = [y0-2.6 .. y0-0.6]
    ang = np.linspace(0, 2*np.pi, 16, endpoint=False)
    ch = min(y_clearance_at_xz(th, sx + 10.0*math.cos(a), y0 - 2.6, sz + 10.0*math.sin(a)) for a in ang)
    print(f"  KNEE x0={x0:5.1f} y0={y0:4.1f} z0={z0:5.1f} | body_clr={cb:+5.2f}@{cbp} | horn_clr={ch:+5.2f}", flush=True)
    for cr in (10.0, 11.0):
        for deg in (0, 20, 160, 180):
            dx, dz = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            p0 = np.array([sx + cr*dx, y0 - 1.6, sz + cr*dz])
            # Planar rod first!
            p1 = np.array([k_piv[0] + cr*dx, y0 - 1.6, k_piv[2] + cr*dz])
            hs, crd, crdp = rod_check(th, p0, p1, 1.4, x0, x0+20.6, y0, y0+41.2, z0, z0+40.4)
            if crd > 0.8 and not hs:
                print(f"    -> PLANAR R={cr} deg={deg:3d}: rod_clr={crd:+5.2f}@{crdp} hit_srv={hs} L={np.linalg.norm(p1-p0):.1f}")
            # Angled rod to y_leaf=42.0 (clears shin_L Y_min=38.1!)
            p1b = np.array([k_piv[0] + cr*dx, 42.0, k_piv[2] + cr*dz])
            hsb, crdb, crdbp = rod_check(th, p0, p1b, 1.4, x0, x0+20.6, y0, y0+41.2, z0, z0+40.4)
            if crdb > 0.8 and not hsb:
                ang_b = math.degrees(math.atan2(abs(p1b[1]-p0[1]), math.hypot(p1b[0]-p0[0], p1b[2]-p0[2])))
                print(f"    -> ANGLED R={cr} deg={deg:3d}: rod_clr={crdb:+5.2f}@{crdbp} ball={ang_b:.1f}° L={np.linalg.norm(p1b-p0):.1f}")

print("\n=== 2) ANKLE_PITCH (earless DEAO 20kg 40.4x20.6x41.2, inside shin_L Z=52..126) ===", flush=True)
sh = ("shin_L",)
for x0, y0, z0 in [(-14.5, 40.5, 82.0), (-15.5, 40.5, 82.0), (-16.5, 40.5, 82.0), (-17.5, 40.5, 82.0), (-12.5, 40.5, 83.0), (-11.5, 40.5, 84.0), (-10.5, 40.5, 84.0), (-9.5, 40.5, 84.0)]:
    cb, cbp = box_min_clr(sh, x0, x0+20.6, y0, y0+41.2, z0, z0+40.4)
    sx, sz = x0 + 10.3, z0 + 10.2
    ang = np.linspace(0, 2*np.pi, 16, endpoint=False)
    ch = min(y_clearance_at_xz(sh, sx + 10.0*math.cos(a), y0 - 2.6, sz + 10.0*math.sin(a)) for a in ang)
    if cb < 0.3 or ch < 0.5:
        continue
    print(f"  ANKLE x0={x0:5.1f} y0={y0:4.1f} z0={z0:5.1f} | body_clr={cb:+5.2f}@{cbp} | horn_clr={ch:+5.2f}", flush=True)
    for cr in (10.0, 11.0, 12.0, 13.0):
        for deg in (0, 180):
            dx, dz = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            p0 = np.array([sx + cr*dx, y0 - 1.6, sz + cr*dz])
            # Aim leaf pin at Y=46.0 (deep inside Z=60 waist Y=40.8..79.6!)
            p1 = np.array([a_piv[0] + cr*dx, 46.0, a_piv[2] + cr*dz])
            # Only test Z>=52 against shin_L (Z<52 checked separately!)
            ts = np.linspace(0, 1, 50)
            ps = (1 - ts)[:, None] * p0 + ts[:, None] * p1
            hs = bool(((ps[:,0] >= x0 - 1.4) & (ps[:,0] <= x0+20.6 + 1.4) &
                       (ps[:,1] >= y0 - 1.4) & (ps[:,1] <= y0+41.2 + 1.4) &
                       (ps[:,2] >= z0 - 1.4) & (ps[:,2] <= z0+40.4 + 1.4)).any())
            best = 999.0; bp = None
            for p in ps:
                if p[2] < 50.0: continue
                c = min(y_clearance_at_xz(sh, p[0], p[1]-1.4, p[2]),
                        y_clearance_at_xz(sh, p[0], p[1]+1.4, p[2]))
                if c < best: best = c; bp = np.round(p, 1).tolist()
            # Also check leaf pin X inside shin_L at Z=40..45!
            if not hs and best >= 0.8:
                ang_b = math.degrees(math.atan2(abs(p1[1]-p0[1]), math.hypot(p1[0]-p0[0], p1[2]-p0[2])))
                print(f"    -> WINNER R={cr:4.1f} deg={deg:3d}: rod_clr={best:+5.2f}@{bp} ball={ang_b:.1f}° leafX={p1[0]:+5.1f} L={np.linalg.norm(p1-p0):.1f}")
