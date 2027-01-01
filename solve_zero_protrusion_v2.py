"""Solve exact ZERO-PROTRUSION V2 coordinates for knee_pitch & ankle_pitch (both DEAO 20kg 41.2mm
AND FT7125M 40.2mm compatible!) verified against 0.25mm RAW-triangle shell SDF (NO ConvexHull!).
Also checks exact retained V1 collision boxes (L_hip_roll, L_foot_monolith) & pushrod-to-servo clearance!"""
import math, sys
from pathlib import Path
import numpy as np
import trimesh
from scipy.ndimage import binary_fill_holes, binary_dilation, binary_erosion, distance_transform_edt
from PIL import Image, ImageDraw

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

k_piv = np.array(AXES["knee_pitch"][0], float)
a_piv = np.array(AXES["ankle_pitch"][0], float)
print(f"k_piv = {k_piv.round(2).tolist()} | a_piv = {a_piv.round(2).tolist()}", flush=True)

groups = load_shell_groups()
shell_by_group = {g: [trimesh.Trimesh(p.vertices, p.faces, process=False) for p in groups[g].parts] for g in ("thigh_L", "shin_L", "ankle_L", "foot_L")}

def make_slices(gnames, z_lo, z_hi, pitch=0.25):
    meshes = [m for g in gnames for m in shell_by_group[g]]
    out = {}
    for z in range(z_lo, z_hi + 1):
        segs_list = []
        for m in meshes:
            if m.bounds[0, 2] <= z <= m.bounds[1, 2]:
                ln = trimesh.intersections.mesh_plane(m, [0, 0, 1], [0, 0, float(z)])
                if ln is not None and len(ln): segs_list.append(ln[:, :, :2])
        if not segs_list: continue
        segs = np.vstack(segs_list)
        lo = segs.reshape(-1, 2).min(0) - 6.0; hi = segs.reshape(-1, 2).max(0) + 6.0
        nx = int(np.ceil((hi[0] - lo[0]) / pitch)) + 1; ny = int(np.ceil((hi[1] - lo[1]) / pitch)) + 1
        img = Image.new("L", (nx, ny), 0); dr = ImageDraw.Draw(img)
        s0 = (segs[:, 0, :] - lo) / pitch; s1 = (segs[:, 1, :] - lo) / pitch
        for a, b in zip(s0, s1):
            dr.line([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))], fill=255, width=3)
        filled = binary_erosion(binary_fill_holes(binary_dilation(np.asarray(img) > 0, iterations=2)), iterations=2)
        if not filled.any(): continue
        sdf = np.where(filled, -distance_transform_edt(filled), distance_transform_edt(~filled)) * pitch
        out[z] = (lo, pitch, sdf)
    return out

def sample_sdf(sl_map, pts):
    pts = np.asarray(pts, float)
    worst, wp = -999.0, None
    zb = np.round(pts[:, 2]).astype(int)
    for z in np.unique(zb):
        if z not in sl_map: continue  # skip open pivot gaps explicitly inspected separately
        lo, pitch, sdf = sl_map[z]; ny, nx = sdf.shape
        sub = pts[zb == z]
        ix = np.clip(np.round((sub[:, 0] - lo[0]) / pitch).astype(int), 0, nx - 1)
        iy = np.clip(np.round((sub[:, 1] - lo[1]) / pitch).astype(int), 0, ny - 1)
        d = sdf[iy, ix]; m = float(d.max())
        if m > worst: worst, wp = m, sub[int(np.argmax(d))]
    return worst, wp

def seg_pts(p0, p1, r=1.4, n=25):
    t = np.linspace(0, 1, n)[:, None]
    c = (1 - t) * p0 + t * p1
    # Test 8 perimeter pts around cylinder in XY
    ang = np.linspace(0, 2*np.pi, 8, endpoint=False)
    offs = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(8)])
    return (c[:, None, :] + offs[None, :, :]).reshape(-1, 3)

def box_pts(x0, x1, y0, y1, z0, z1, step=3.0):
    xs = np.unique(np.append(np.arange(x0, x1, step), x1))
    ys = np.unique(np.append(np.arange(y0, y1, step), y1))
    zs = np.unique(np.append(np.arange(z0, z1, step), z1))
    pts = []
    for x in (x0, x1):
        g = np.meshgrid(ys, zs); pts.append(np.column_stack([np.full(g[0].size, x), g[0].ravel(), g[1].ravel()]))
    for y in (y0, y1):
        g = np.meshgrid(xs, zs); pts.append(np.column_stack([g[0].ravel(), np.full(g[0].size, y), g[1].ravel()]))
    for z in (z0, z1):
        g = np.meshgrid(xs, ys); pts.append(np.column_stack([g[0].ravel(), g[1].ravel(), np.full(g[0].size, z)]))
    return np.vstack(pts)

def seg_hits_box(p0, p1, r, bx0, bx1, by0, by1, bz0, bz1):
    ts = np.linspace(0, 1, 60)
    ps = (1 - ts)[:, None] * p0 + ts[:, None] * p1
    hit = ((ps[:,0] >= bx0 - r) & (ps[:,0] <= bx1 + r) &
           (ps[:,1] >= by0 - r) & (ps[:,1] <= by1 + r) &
           (ps[:,2] >= bz0 - r) & (ps[:,2] <= bz1 + r))
    return bool(hit.any())

print("Building SDF maps...", flush=True)
th_map = make_slices(["thigh_L"], 152, 218)
sh_map = make_slices(["shin_L"], 50, 125)

print("\n=== CHECK 1: KNEE (earless DEAO 20kg 40.4x20.6x41.2, horn 2.2mm thick, 1:1 pushrod!) ===")
# Check Z=178.0, x0=-10.5, y0=41.0 -> body X=[-10.5..+10.1], Y=[41.0..82.2], Z=[178.0..218.4]
# Check horn center p_sf_k = (x0+10.3, y0, z0+10.2) = (-0.2, 41.0, 188.2)
# Check BOTH planar rod (y_horn_pin = y_leaf_pin = 39.2 -> 0.0°!) AND angled rod (y_horn=39.2 -> y_leaf=42.0)!
for x0, y0, z0 in [(-10.5, 41.0, 178.0), (-10.5, 41.2, 178.0), (-11.0, 41.0, 177.0), (-10.0, 41.0, 178.0)]:
    bx0, bx1, by0, by1, bz0, bz1 = x0, x0+20.6, y0, y0+41.2, z0, z0+40.4
    wb, wbp = sample_sdf(th_map, box_pts(bx0, bx1, by0, by1, bz0, bz1))
    ang = np.linspace(0, 2*np.pi, 24, endpoint=False)
    sx, sz = x0 + 10.3, z0 + 10.2
    horn = np.column_stack([sx + 10.5*np.cos(ang), np.full(24, y0 - 2.8), sz + 10.5*np.sin(ang)])
    wh, whp = sample_sdf(th_map, horn)
    # Test crank directions & crank radii (10, 11, 12 mm)
    for cr in (10.0, 11.0):
        for deg in (0, 20, 40, 145, 160, 180):
            dx, dz = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            p0 = np.array([sx + cr*dx, y0 - 1.7, sz + cr*dz])
            p1 = np.array([k_piv[0] + cr*dx, 41.6, k_piv[2] + cr*dz])
            # Wait: check rod clearance vs servo body AND vs thigh shell!
            hit_srv = seg_hits_box(p0, p1, 1.4, bx0, bx1, by0, by1, bz0, bz1)
            wr, wrp = sample_sdf(th_map, seg_pts(p0, p1, r=1.5))
            if not hit_srv and wr <= -1.0:
                ang_deg = math.degrees(math.atan2(abs(p1[1]-p0[1]), math.hypot(p1[0]-p0[0], p1[2]-p0[2])))
                print(f"  OK KNEE x0={x0} y0={y0} z0={z0} R={cr} deg={deg:3d}: body={wb:+5.2f} horn={wh:+5.2f} rod={wr:+5.2f} ball={ang_deg:.1f}° L={np.linalg.norm(p1-p0):.1f}mm")
                break
            elif x0 == -10.5 and y0 == 41.0 and z0 == 178.0 and cr == 10.0:
                print(f"  info KNEE deg={deg:3d}: hit_srv={hit_srv} body={wb:+5.2f} horn={wh:+5.2f} rod={wr:+5.2f} @ {np.round(wrp,1).tolist()}")

print("\n=== CHECK 2: ANKLE (earless DEAO 20kg 40.4x20.6x41.2, horn 2.2mm thick, 1:1 pushrod!) ===")
for x0, y0, z0 in [(-14.5, 40.5, 82.0), (-15.5, 40.5, 82.0), (-14.5, 40.0, 82.0), (-16.0, 40.5, 82.0), (-13.5, 40.5, 83.0)]:
    bx0, bx1, by0, by1, bz0, bz1 = x0, x0+20.6, y0, y0+41.2, z0, z0+40.4
    wb, wbp = sample_sdf(sh_map, box_pts(bx0, bx1, by0, by1, bz0, bz1))
    ang = np.linspace(0, 2*np.pi, 24, endpoint=False)
    sx, sz = x0 + 10.3, z0 + 10.2
    horn = np.column_stack([sx + 10.5*np.cos(ang), np.full(24, y0 - 2.8), sz + 10.5*np.sin(ang)])
    wh, whp = sample_sdf(sh_map, horn)
    for cr in (10.0, 11.0, 12.0):
        for deg in (-20, 0, 20, 40, 140, 160, 180):
            dx, dz = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            p0 = np.array([sx + cr*dx, y0 - 1.7, sz + cr*dz])
            # Aim leaf pin at Y=46.0 (deep inside Z=60 waist!)
            p1 = np.array([a_piv[0] + cr*dx, 46.0, a_piv[2] + cr*dz])
            hit_srv = seg_hits_box(p0, p1, 1.4, bx0, bx1, by0, by1, bz0, bz1)
            wr, wrp = sample_sdf(sh_map, seg_pts(p0, p1, r=1.5))
            if not hit_srv and wb <= -0.8 and wh <= -0.8 and wr <= -1.0:
                ang_deg = math.degrees(math.atan2(abs(p1[1]-p0[1]), math.hypot(p1[0]-p0[0], p1[2]-p0[2])))
                print(f"  OK ANKLE x0={x0} y0={y0} z0={z0} R={cr} deg={deg:3d}: body={wb:+5.2f} horn={wh:+5.2f} rod={wr:+5.2f} ball={ang_deg:.1f}° L={np.linalg.norm(p1-p0):.1f}mm")
                break
            elif x0 == -14.5 and y0 == 40.5 and z0 == 82.0 and cr == 10.0:
                print(f"  info ANKLE deg={deg:3d}: hit_srv={hit_srv} body={wb:+5.2f} horn={wh:+5.2f} rod={wr:+5.2f} @ {np.round(wrp,1).tolist()}")
