"""FAST, EXACT raw-triangle 2D-raster + hole-fill exterior protrusion audit (NO ConvexHull!).
For every 1.0 mm Z slice of every stock shell group from 01_Reference_Models/Q1_594mm_Stock_Shell.3mf:
  1) Intersect ALL raw triangles with plane Z = z
  2) Rasterize exact 2D line segments onto a 0.25 mm grid (dilated 2 px = 0.5 mm to seal tiny CAD seams)
  3) binary_fill_holes -> fills the TRUE concave interior while preserving ALL exterior tapers/dents!
  4) distance_transform_edt -> exact SDF (negative = inside, positive = OUTSIDE in mm!)
  5) Check ALL 39 V2 solids (both L & R!) AND plot a clear visual PNG of thigh_L, shin_L, torso & pelvis!
"""
import json, sys
from pathlib import Path
import numpy as np
import trimesh
import cadquery as cq
from scipy.ndimage import binary_fill_holes, binary_dilation, binary_erosion, distance_transform_edt
from PIL import Image, ImageDraw
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups

def load_step(path):
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    r = STEPCAFControl_Reader(); r.SetNameMode(True); r.ReadFile(str(path)); r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); lb = TDF_LabelSequence(); st.GetFreeShapes(lb)
    out = {}
    def walk(lbl, loc, nm=""):
        n = TDataStd_Name()
        if not nm and lbl.FindAttribute(TDataStd_Name.GetID_s(), n):
            nm = n.Get().ToExtString()
        if st.IsAssembly_s(lbl):
            kids = TDF_LabelSequence(); st.GetComponents_s(lbl, kids)
            for i in range(1, kids.Length() + 1):
                kl = kids.Value(i); knm = ""
                nn = TDataStd_Name()
                if kl.FindAttribute(TDataStd_Name.GetID_s(), nn): knm = nn.Get().ToExtString()
                l2 = loc.Multiplied(st.GetLocation_s(kl)); t = TDF_Label()
                if st.IsReference_s(kl) and st.GetReferredShape_s(kl, t): walk(t, l2, knm)
                else: walk(kl, l2, knm)
        elif nm:
            out[nm] = cq.Shape(st.GetShape_s(lbl).Moved(loc))
    for i in range(1, lb.Length() + 1):
        walk(lb.Value(i), TopLoc_Location())
    return out

def raster_slice_sdf(meshes, z, pitch=0.25):
    """Return (origin_xy, inside_bool, sdf_float) for union of raw meshes at Z=z."""
    segs_list = []
    for m in meshes:
        if m.bounds[0, 2] <= z <= m.bounds[1, 2]:
            ln = trimesh.intersections.mesh_plane(m, [0, 0, 1], [0, 0, z])
            if ln is not None and len(ln):
                segs_list.append(ln[:, :, :2])
    if not segs_list:
        return None
    segs = np.vstack(segs_list)
    pad = 8.0
    lo = segs.reshape(-1, 2).min(0) - pad
    hi = segs.reshape(-1, 2).max(0) + pad
    nx = int(np.ceil((hi[0] - lo[0]) / pitch)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / pitch)) + 1
    img = Image.new("L", (nx, ny), 0)
    draw = ImageDraw.Draw(img)
    s0 = (segs[:, 0, :] - lo) / pitch
    s1 = (segs[:, 1, :] - lo) / pitch
    for a, b in zip(s0, s1):
        draw.line([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))], fill=255, width=3)
    wall = np.asarray(img) > 0  # shape (ny, nx)
    # Close tiny gaps (~0.5mm) then fill enclosed interior cavities, erode 1px to remove draw bloat!
    filled = binary_erosion(binary_fill_holes(binary_dilation(wall, iterations=2)), iterations=2)
    if not filled.any():
        filled = binary_fill_holes(wall)
    sdf = np.where(filled, -distance_transform_edt(filled), distance_transform_edt(~filled)) * pitch
    return lo, pitch, filled, sdf

def sample_sdf(sl, xy):
    lo, pitch, _, sdf = sl
    ny, nx = sdf.shape
    ix = np.round((xy[:, 0] - lo[0]) / pitch).astype(int)
    iy = np.round((xy[:, 1] - lo[1]) / pitch).astype(int)
    cx = np.clip(ix, 0, nx - 1)
    cy = np.clip(iy, 0, ny - 1)
    d = sdf[cy, cx].copy()
    # Add out-of-grid distance if any
    dx = np.maximum(0.0, np.maximum(lo[0] - xy[:, 0], xy[:, 0] - (lo[0] + (nx - 1) * pitch)))
    dy = np.maximum(0.0, np.maximum(lo[1] - xy[:, 1], xy[:, 1] - (lo[1] + (ny - 1) * pitch)))
    return d + np.hypot(dx, dy)

print("1) Loading raw stock shell meshes...", flush=True)
groups = load_shell_groups()
shell_by_group = {g: [trimesh.Trimesh(p.vertices, p.faces, process=False) for p in groups[g].parts] for g in groups}
# Also pre-make combined torso+pelvis+hip_pitch list
slice_cache = {}
def get_slice(gnames_key, z_int):
    k = (gnames_key, z_int)
    if k in slice_cache:
        return slice_cache[k]
    meshes = [m for g in gnames_key for m in shell_by_group.get(g, [])]
    sl = raster_slice_sdf(meshes, float(z_int), pitch=0.25)
    slice_cache[k] = sl
    return sl

def allowed_groups(nm):
    side = "L" if "_L_" in nm else ("R" if "_R_" in nm else None)
    if "hip_pitch" in nm or "chest_spine" in nm:
        if "torque_tube" in nm or "pillow_block" in nm or "623ZZ" in nm or "625ZZ" in nm or "axle_5mm" in nm:
            return ("torso", "pelvis", f"hip_pitch_{side}")
        return ("torso", "pelvis")
    if "knee_" in nm:
        if "crank_leaf" in nm or "623ZZ" in nm or "625ZZ" in nm or "axle_5mm" in nm:
            return (f"thigh_{side}", f"shin_{side}")
        return (f"thigh_{side}",)
    if "ankle_" in nm:
        if "crank_leaf" in nm or "623ZZ" in nm or "625ZZ" in nm or "axle_5mm" in nm:
            return (f"shin_{side}", f"ankle_{side}", f"foot_{side}")
        return (f"shin_{side}", f"ankle_{side}")
    return ("torso", "pelvis")

print("2) Checking ALL 39 V2 solids against TRUE raw shell slices (NO ConvexHull!)...", flush=True)
v2 = load_step(D6 / "Q1_V2_NoBowden_Hardware.step")
report = {}
v2_pts_map = {}
for nm, sh in sorted(v2.items()):
    vs, ts = sh.tessellate(0.35)
    pts = np.array([[p.x, p.y, p.z] for p in vs], float)
    if len(ts):
        pts = np.vstack([pts, pts[np.asarray(ts, int)].mean(axis=1)])
    v2_pts_map[nm] = pts
    gkey = allowed_groups(nm)
    z_bins = np.round(pts[:, 2]).astype(int)
    worst = -999.0
    worst_pt = None
    out_pts = []
    for z in np.unique(z_bins):
        sl = get_slice(gkey, int(z))
        sub = pts[z_bins == z]
        if sl is None:
            out_pts.append(sub)
            if worst < 99.0:
                worst = 99.0; worst_pt = sub[0].round(2).tolist()
            continue
        sd = sample_sdf(sl, sub[:, :2])
        m = float(sd.max())
        if m > worst:
            worst = m
            worst_pt = sub[int(np.argmax(sd))].round(2).tolist()
        bad = sd > 0.05
        if bad.any():
            out_pts.append(sub[bad])
    n_out = sum(len(a) for a in out_pts)
    span = None
    if out_pts:
        arr = np.vstack(out_pts)
        span = [arr.min(0).round(1).tolist(), arr.max(0).round(1).tolist()]
    report[nm] = {"groups": list(gkey), "n_out": n_out, "worst_sdf_mm": round(worst, 2), "worst_pt": worst_pt, "out_bbox": span}
    flag = "CLEAN" if n_out == 0 else f"PROTRUDES +{worst:5.2f}mm ({n_out:4d} pts)"
    ext = f" @ {worst_pt} span={span}" if span else ""
    print(f"  {nm:32s} | {flag:28s}{ext}", flush=True)

print("\n3) EXACT TRUE INTERIOR CAVITY TABLES (0.25mm raster of raw stock shell!):", flush=True)
def cavity_row(gkey, z):
    sl = get_slice(gkey, z)
    if sl is None:
        return None
    lo, pitch, filled, sdf = sl
    ys, xs = np.where(filled)
    if len(xs) == 0:
        return None
    # True outer bounds AND width at centroid + at X=0, -5, +5, -10, +10
    x0 = lo[0] + xs.min() * pitch; x1 = lo[0] + xs.max() * pitch
    y0 = lo[1] + ys.min() * pitch; y1 = lo[1] + ys.max() * pitch
    # Measure Y span at X = -10, -5, 0, +5, +10 (and X span at Y=mid)
    y_by_x = {}
    for xq in (-10, 0, 10):
        ix = int(round((xq - lo[0]) / pitch))
        if 0 <= ix < filled.shape[1]:
            col = np.where(filled[:, ix])[0]
            if len(col):
                y_by_x[xq] = (round(lo[1] + col.min() * pitch, 1), round(lo[1] + col.max() * pitch, 1))
    return x0, x1, y0, y1, y_by_x

for label, gkey, zs in [
    ("thigh_L", ("thigh_L",), list(range(135, 226, 5))),
    ("shin_L",  ("shin_L",),  list(range(35, 161, 5))),
    ("shin_L+ankle_L", ("shin_L", "ankle_L"), list(range(25, 65, 5))),
    ("torso+pelvis", ("torso", "pelvis"), list(range(290, 425, 10))),
]:
    print(f"\n  {label}:", flush=True)
    for z in zs:
        r = cavity_row(gkey, z)
        if r is None:
            print(f"    Z={z:3d}: (empty)", flush=True)
            continue
        x0, x1, y0, y1, yx = r
        s = " ".join(f"X={k}:{v[0]}..{v[1]}" for k, v in yx.items())
        print(f"    Z={z:3d}: X[{x0:5.1f},{x1:5.1f}] Y[{y0:5.1f},{y1:5.1f}] | {s}", flush=True)

# 4) Render quick visual PNG of 4 key heights for thigh_L & shin_L & torso
print("\n4) Saving V2_TRUE_SHELL_CHECK.png...", flush=True)
panels = [
    ("thigh_L @ Z=185 (knee servo)", ("thigh_L",), 185, "knee"),
    ("thigh_L @ Z=168 (knee horn/rod)", ("thigh_L",), 168, "knee"),
    ("shin_L @ Z=90 (ankle servo)", ("shin_L",), 90, "ankle"),
    ("shin_L @ Z=60 (ankle rod)", ("shin_L",), 60, "ankle"),
    ("shin_L+ankle_L @ Z=42 (ankle carrier/leaf)", ("shin_L", "ankle_L"), 42, "ankle"),
    ("torso @ Z=370 (chest FT7125M)", ("torso", "pelvis"), 370, "hip_pitch"),
]
W, H = 360, 360
canvas = Image.new("RGB", (W * 3, H * 2), (24, 28, 34))
draw = ImageDraw.Draw(canvas)
for i, (title, gkey, z, tag) in enumerate(panels):
    ox = (i % 3) * W; oy = (i // 3) * H
    sl = get_slice(gkey, z)
    if sl is None: continue
    lo, pitch, filled, sdf = sl
    ys, xs = np.where(filled)
    cx = lo[0] + 0.5 * (xs.min() + xs.max()) * pitch
    cy = lo[1] + 0.5 * (ys.min() + ys.max()) * pitch
    span = max((xs.max() - xs.min()) * pitch, (ys.max() - ys.min()) * pitch, 60.0) + 28.0
    sc = (W - 40) / span
    def to_px(x, y):
        return (ox + W/2 + (x - cx) * sc, oy + H/2 - (y - cy) * sc)
    # Draw shell fill in translucent steel blue
    for r_y in range(0, filled.shape[0], 2):
        row = np.where(filled[r_y])[0]
        if len(row):
            wy = lo[1] + r_y * pitch
            # Draw spans cleanly
            splits = np.where(np.diff(row) > 1)[0] + 1
            for seg in np.split(row, splits):
                if len(seg):
                    p0 = to_px(lo[0] + seg[0] * pitch, wy)
                    p1 = to_px(lo[0] + seg[-1] * pitch, wy)
                    draw.line([p0, p1], fill=(55, 80, 100), width=2)
    # Draw V2 parts near Z +- 2.0 mm (green inside, RED outside!)
    for nm, pts in v2_pts_map.items():
        if tag not in nm or nm.startswith("V2_R_"): continue
        m = np.abs(pts[:, 2] - z) <= 2.5
        if not m.any(): continue
        sub = pts[m]
        sd = sample_sdf(sl, sub[:, :2])
        for p, d in zip(sub[::max(1, len(sub)//600)], sd[::max(1, len(sub)//600)]):
            px, py = to_px(p[0], p[1])
            col = (255, 65, 65) if d > 0.05 else (70, 225, 160)
            draw.ellipse([px-1.5, py-1.5, px+1.5, py+1.5], fill=col)
    draw.text((ox + 10, oy + 8), title, fill=(235, 240, 245))
    draw.text((ox + 10, oy + 24), "RED = OUTSIDE SHELL | GREEN = INSIDE", fill=(255, 140, 120))
canvas.save(D6 / "V2_TRUE_SHELL_CHECK.png")
(D6 / "V2_TRUE_SHELL_AUDIT.json").write_text(json.dumps(report, indent=2))
print("DONE! Saved V2_TRUE_SHELL_AUDIT.json + V2_TRUE_SHELL_CHECK.png", flush=True)
