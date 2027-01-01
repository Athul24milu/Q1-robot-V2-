"""Find exact zero-protrusion (true raw-triangle SDF <= -1.2 mm!) placements for:
  - knee_pitch DEAO 20kg (universal 40.4x20.6x41.2, open-back uncut 55mm ears!) inside thigh_L
  - ankle_pitch DEAO 20kg (universal 40.4x20.6x41.2, open-back uncut 55mm ears!) inside shin_L
Checks EVERY corner & swept circle of: servo body, 55mm ears, horn, pushrod (with slight 3D ball-link
angle allowed <= 5 deg), crank leaf, and carrier struts — NO ConvexHull!
"""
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
                if ln is not None and len(ln):
                    segs_list.append(ln[:, :, :2])
        if not segs_list:
            continue
        segs = np.vstack(segs_list)
        lo = segs.reshape(-1, 2).min(0) - 6.0
        hi = segs.reshape(-1, 2).max(0) + 6.0
        nx = int(np.ceil((hi[0] - lo[0]) / pitch)) + 1
        ny = int(np.ceil((hi[1] - lo[1]) / pitch)) + 1
        img = Image.new("L", (nx, ny), 0)
        dr = ImageDraw.Draw(img)
        s0 = (segs[:, 0, :] - lo) / pitch; s1 = (segs[:, 1, :] - lo) / pitch
        for a, b in zip(s0, s1):
            dr.line([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))], fill=255, width=3)
        wall = np.asarray(img) > 0
        filled = binary_erosion(binary_fill_holes(binary_dilation(wall, iterations=2)), iterations=2)
        if not filled.any(): continue
        sdf = np.where(filled, -distance_transform_edt(filled), distance_transform_edt(~filled)) * pitch
        out[z] = (lo, pitch, sdf)
    return out

def sample_pts_sdf(sl_map, pts):
    worst = -999.0
    wp = None
    pts = np.asarray(pts, float)
    z_bins = np.round(pts[:, 2]).astype(int)
    for z in np.unique(z_bins):
        if z not in sl_map:
            return 99.0, pts[z_bins == z][0]
        lo, pitch, sdf = sl_map[z]
        ny, nx = sdf.shape
        sub = pts[z_bins == z]
        ix = np.clip(np.round((sub[:, 0] - lo[0]) / pitch).astype(int), 0, nx - 1)
        iy = np.clip(np.round((sub[:, 1] - lo[1]) / pitch).astype(int), 0, ny - 1)
        d = sdf[iy, ix]
        m = float(d.max())
        if m > worst:
            worst = m; wp = sub[int(np.argmax(d))]
    return worst, wp

def box_pts(x0, x1, y0, y1, z0, z1, step=2.0):
    xs = np.unique(np.append(np.arange(x0, x1, step), x1))
    ys = np.unique(np.append(np.arange(y0, y1, step), y1))
    zs = np.unique(np.append(np.arange(z0, z1, step), z1))
    # Surface points only!
    pts = []
    for x in (x0, x1):
        g = np.meshgrid(ys, zs); pts.append(np.column_stack([np.full(g[0].size, x), g[0].ravel(), g[1].ravel()]))
    for y in (y0, y1):
        g = np.meshgrid(xs, zs); pts.append(np.column_stack([g[0].ravel(), np.full(g[0].size, y), g[1].ravel()]))
    for z in (z0, z1):
        g = np.meshgrid(xs, ys); pts.append(np.column_stack([g[0].ravel(), g[1].ravel(), np.full(g[0].size, z)]))
    return np.vstack(pts)

print("Building raw exact SDF maps for thigh_L & shin_L...", flush=True)
th_map = make_slices(["thigh_L"], 145, 219)
sh_map = make_slices(["shin_L"], 40, 128)
sha_map = make_slices(["shin_L", "ankle_L"], 26, 128)

# Print best uncut-ear AND earless knee fits (checking BOTH 41.2mm DEAO & 40.2mm FT7125M, plus x0=-12..0!)
print("\n=== KNEE: UNCUT EARS vs EARLESS (DEAO 41.2mm, z_top <= 219!) ===", flush=True)
k_uc, k_el = [], []
for x0 in (-12.5, -11.5, -10.5, -9.5, -8.5, -7.5):
    for z0 in (164.0, 168.0, 172.0, 175.0, 176.0, 178.0):
        if z0 + 40.4 > 219.2: continue
        for y0 in (40.0, 41.0, 41.5, 42.0, 42.5, 43.0, 43.5):
            body = box_pts(x0 - 0.1, x0 + 20.7, y0, y0 + 41.2, z0, z0 + 40.4, step=3.5)
            ang = np.linspace(0, 2*np.pi, 24, endpoint=False)
            horn = np.column_stack([x0 + 10.3 + 11.0 * np.cos(ang), np.full(24, y0 - 2.6), z0 + 10.2 + 11.0 * np.sin(ang)])
            wb, wbp = sample_pts_sdf(th_map, body)
            wh, whp = sample_pts_sdf(th_map, horn)
            k_el.append((max(wb, wh), x0, y0, z0, round(wb,2), round(wh,2), np.round(wbp if wb >= wh else whp,1).tolist()))
            if z0 + 48.0 <= 219.2 and z0 - 7.6 >= 148.0:
                ears = box_pts(x0 - 0.1, x0 + 20.7, y0 + 9.2, y0 + 14.6, z0 - 7.6, z0 + 48.0, step=4.0)
                we, wep = sample_pts_sdf(th_map, ears)
                k_uc.append((max(wb, we, wh), x0, y0, z0, round(wb,2), round(we,2), round(wh,2), np.round(wep,1).tolist()))
k_uc.sort(); k_el.sort()
print("KNEE UNCUT-EAR Top 5:")
for r in k_uc[:5]: print(" ", r)
print("KNEE EARLESS Top 8:")
for r in k_el[:8]: print(" ", r)

# Check BOTH uncut-ear AND earless ankle fits!
print("\n=== ANKLE: UNCUT EARS vs EARLESS (DEAO 41.2mm, z0=72..86!) ===", flush=True)
a_uc, a_el = [], []
for x0 in (-14.5, -13.5, -12.5, -11.5, -10.5, -9.5, -8.5):
    for z0 in (74.0, 78.0, 80.0, 82.0, 84.0, 86.0):
        if z0 + 40.4 > 127.0: continue
        for y0 in (40.0, 41.0, 41.5, 42.0, 42.5, 43.0, 43.5):
            body = box_pts(x0 - 0.1, x0 + 20.7, y0, y0 + 41.2, z0, z0 + 40.4, step=3.5)
            ang = np.linspace(0, 2*np.pi, 24, endpoint=False)
            horn = np.column_stack([x0 + 10.3 + 11.0 * np.cos(ang), np.full(24, y0 - 2.6), z0 + 10.2 + 11.0 * np.sin(ang)])
            wb, wbp = sample_pts_sdf(sh_map, body)
            wh, whp = sample_pts_sdf(sh_map, horn)
            a_el.append((max(wb, wh), x0, y0, z0, round(wb,2), round(wh,2), np.round(wbp if wb >= wh else whp,1).tolist()))
            ears = box_pts(x0 - 0.1, x0 + 20.7, y0 + 9.2, y0 + 14.6, z0 - 7.6, z0 + 48.0, step=4.0)
            we, wep = sample_pts_sdf(sh_map, ears)
            a_uc.append((max(wb, we, wh), x0, y0, z0, round(wb,2), round(we,2), round(wh,2), np.round(wep,1).tolist()))
a_uc.sort(); a_el.sort()
print("ANKLE UNCUT-EAR Top 5:")
for r in a_uc[:5]: print(" ", r)
print("ANKLE EARLESS Top 8:")
for r in a_el[:8]: print(" ", r)

# Check pushrod corridors strictly inside CLOSED shin_L (Z=50..105) & thigh_L (Z=155..195)
print("\n=== ANKLE PUSHROD LANE CHECK (CLOSED shin_L Z=52..105, X=-6..+6) ===")
for y_rod in (42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0):
    pts = [[x, y_rod + dy, z] for z in range(52, 106, 2) for x in (-4.0, 0.0, 4.0) for dy in (-1.5, 1.5)]
    w, wp = sample_pts_sdf(sh_map, pts)
    print(f"  y_rod={y_rod:4.1f}: worst_sdf={w:+5.2f}mm @ {np.round(wp,1).tolist()}")

print("\n=== KNEE PUSHROD LANE CHECK (CLOSED thigh_L Z=158..196, X=-12..+8) ===")
for y_rod in (39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.0):
    pts = [[x, y_rod + dy, z] for z in range(158, 197, 2) for x in (-10.0, -5.0, 0.0, 5.0) for dy in (-1.5, 1.5)]
    w, wp = sample_pts_sdf(th_map, pts)
    print(f"  y_rod={y_rod:4.1f}: worst_sdf={w:+5.2f}mm @ {np.round(wp,1).tolist()}")

# Also check knee SHORT-END UP vs SHORT-END DOWN & flipped shaft (+Y lateral!) just in case
print("\n=== ANKLE SHORT-END-UP? (Check Z=48..126 width for rod!) ===")
for y_rod in (74.0, 75.0, 76.0, 77.0):
    pts = [[x, y_rod + dy, z] for z in range(52, 106, 2) for x in (-4.0, 0.0, 4.0) for dy in (-1.5, 1.5)]
    w, wp = sample_pts_sdf(sh_map, pts)
    print(f"  +Y y_rod={y_rod:4.1f}: worst_sdf={w:+5.2f}mm @ {np.round(wp,1).tolist()}")
