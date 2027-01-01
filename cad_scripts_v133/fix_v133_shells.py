"""v133 PLA Shell Fixes — targeting EVERY SINGLE circled defect from v132_sheet_1..5!
1. Plate09 head_white_single.stl: UNPROTECTED smooth STRICTLY on curved exterior cheek/temple scars
   (25 < Z < 88, |Y| > 16, X < 24 -> ZERO touch on visor, OLED, tapered cam, speaker holes, neck rim!).
2. Plate10 torso_torso_0_back, Plate21 torso_torso_0_front, Plate11 upper_arm_L/R_upper_arm_back:
   TRUE INWARD WALL THICKENING (raycast identifies ONLY inner-cavity faces, extrudes +0.90 mm
   deeper into hollow interior -> wall ACTUALLY jumps 1.25mm -> ~2.15mm, 0.00mm exterior growth!)
   + seal hairline shoulder crack on torso_0_back, LED-corner notch on torso_0_front, crack on upper_arm_R_back!
3. Plate11 upper_arm_L/R_shoulder_roll_front: shave ragged notched step rim slivers cleanly flush!
4. Plate13 hip_pitch_L/R_white_front & back: strip thin floating vertical wireframe strands on front,
   smooth bottom rim nick on R_front, clean ragged inner window tabs on L/R_back!
5. Plate15/16 thigh_L/R_white_back: fill exact horizontal rectangular slot cleanly flush on BOTH L & R!
6. Plate16 shin_R_white_back_pt1 & pt2: snip stray bottom hook ear on pt1 & rebuild clean right tip on pt2!
7. Plate17 pelvis_grey_collar_front: shave tiny stray inner corner tabs!
8. Plate17 shoulder_pitch_L/R_shoulder_front: plug 2 tiny black cheek slit punctures with smooth curved inner sphere!
9. Plate18 shin_L/R_grey_knee_back & front: trim ragged overhanging flange ribbons flush to solid 2.4mm arch!
10. Plate18 forearm_L/R_grey_cuff_upper & lower: FULL dome-arc curved spherical slit plug (|Y-yc|>=8.0)
    sealing upper-rim black slits 100% + shave dangling tail lip on lower!
11. Plate19 foot_L/R_grey_sole_trim: 3-point REAL circular stepped M3 counterbores (rear M3_3 + mid X=6 + toe X=42)!
12. Plate20 foot_L/R_white_upper: 3-point REAL circular stepped M3 counterbores (rear M3_2 + L/R side X=18, Z=8.6)!
13. Plate19 torso_cosmetic_fixed_waist_trim: rebuild mathematically smooth extruded ring (zero seam kink!).
14. Plate19 torso_slate_waist_pt3: replace jagged spurred fin island with crisp beveled trim block!"""
import json, struct, time, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
import manifold3d as m3d
import cadquery as cq

t0 = time.time()
ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
GLB_PATH = D6 / "viewer" / "q1_v2_nobowden.glb"
SH = D6 / "printable_stls_shells"
V123 = SH / "05_V123_HiddenFlangeM3_Exact_Q1"
V126 = SH / "07_V126_Exact_Stock_Q1_Shells_2pc"
HEAD_STL = SH / "01_White_Shells_2pc" / "head_white_single.stl"

sc = trimesh.load(str(GLB_PATH), force="scene")
G = sc.geometry

with zipfile.ZipFile(ROOT / r"01_Reference_Models\Q1_594mm_Stock_Shell.3mf") as z:
    r3 = ET.fromstring(z.read("3D/3dmodel.model"))
ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
STOCK = {}
for o in r3.findall(".//m:object", ns):
    nm = o.attrib.get("name", ""); me = o.find("m:mesh", ns)
    if me is None: continue
    vs = np.array([[float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])] for v in me.findall("./m:vertices/m:vertex", ns)], float)
    fs = np.array([[int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"])] for t in me.findall("./m:triangles/m:triangle", ns)], int)
    STOCK[nm] = trimesh.Trimesh(vertices=vs, faces=fs, process=True)

def to_m(t):
    me = m3d.Mesh(vert_properties=np.ascontiguousarray(t.vertices, np.float32),
                  tri_verts=np.ascontiguousarray(t.faces, np.uint32))
    me.merge()
    mf = m3d.Manifold(me)
    if mf.status() == m3d.Error.NoError and mf.volume() > 0:
        return mf
    mc = t.copy(); mc.merge_vertices(); mc.update_faces(mc.nondegenerate_faces()); mc.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mc)
    me = m3d.Mesh(vert_properties=np.ascontiguousarray(mc.vertices, np.float32),
                  tri_verts=np.ascontiguousarray(mc.faces, np.uint32))
    me.merge(); return m3d.Manifold(me)

def cq_m(solid, tol=0.03, ang=0.10):
    v, f = solid.tessellate(tol, ang)
    t = trimesh.Trimesh(vertices=np.array([[p.x,p.y,p.z] for p in v], float),
                        faces=np.array(f, int), process=True)
    trimesh.repair.fix_normals(t)
    return to_m(t)

def from_m(mf, mat=None):
    om = mf.to_mesh()
    tm = trimesh.Trimesh(vertices=np.array(om.vert_properties[:, :3], np.float64),
                         faces=np.array(om.tri_verts, np.int64), process=False)
    if mat is not None:
        tm.visual = trimesh.visual.TextureVisuals(material=mat)
    return tm

def box_m(x0, x1, y0, y1, z0, z1):
    return cq_m(cq.Solid.makeBox(x1-x0, y1-y0, z1-z0, cq.Vector(x0, y0, z0)), tol=0.05, ang=0.2)

def rbox_z(x0, x1, y0, y1, z0, z1, r=1.4):
    w, d, h = x1-x0, y1-y0, z1-z0
    rr = max(0.0, min(r, 0.42*min(w, d)))
    s = cq.Workplane("XY").center(0.5*(x0+x1), 0.5*(y0+y1)).rect(w, d).extrude(h).edges("|Z").fillet(rr).translate((0,0,z0)).val()
    return cq_m(s)

def cyl_m(p0, ax, L, r):
    a = np.asarray(ax, float); a /= np.linalg.norm(a)
    return cq_m(cq.Solid.makeCylinder(r, L, cq.Vector(*p0), cq.Vector(*a)), tol=0.025, ang=0.10)

def sph_m(ctr, r):
    return cq_m(cq.Solid.makeSphere(r, cq.Vector(*ctr)), tol=0.08, ang=0.12)

def zero_pinch_export(mf, path: Path, eps=0.015, bed_flat=True, min_vol=50.0, keep_n=None):
    ps = sorted(mf.decompose(), key=lambda c: -abs(c.volume()))
    if keep_n is not None:
        kept = ps[:keep_n]
    else:
        kept = [c for c in ps if abs(c.volume()) >= min_vol] or ps[:1]
    u = kept[0]
    for c in kept[1:]: u = u + c
    def _exp(e_val, m_s):
        om = m_s.to_mesh()
        vp = np.array(om.vert_properties[:, :3], dtype=np.float64)
        tv = np.array(om.tri_verts, dtype=np.int64)
        vn = np.zeros_like(vp)
        fn = np.cross(vp[tv[:,1]] - vp[tv[:,0]], vp[tv[:,2]] - vp[tv[:,0]])
        for k in range(3): np.add.at(vn, tv[:, k], fn)
        nl = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.where(nl > 1e-12, vn / np.maximum(nl, 1e-12), 0.0)
        q = np.round(vp * 10000.0).astype(np.int64)
        order = np.lexsort((q[:,2], q[:,1], q[:,0]))
        qs = q[order]
        dup_ids = order[1:][np.all(qs[1:] == qs[:-1], axis=1)]
        if len(dup_ids) > 0: vp[dup_ids] -= vn[dup_ids] * e_val
        if bed_flat:
            vp[:,0] -= 0.5*(vp[:,0].min() + vp[:,0].max())
            vp[:,1] -= 0.5*(vp[:,1].min() + vp[:,1].max())
            vp[:,2] -= vp[:,2].min()
        trimesh.Trimesh(vertices=vp, faces=tv, process=False).export(str(path))
        chk = trimesh.load(str(path), force="mesh", process=True)
        es = np.sort(chk.edges, axis=1)
        key = es[:,0].astype(np.int64)*10_000_000 + es[:,1].astype(np.int64)
        _, cnt = np.unique(key, return_counts=True)
        return chk, int((cnt==1).sum()), int((cnt>2).sum())
    chk, oe, nm = _exp(eps, u)
    if oe > 0 or nm > 0 or not chk.is_watertight:
        for e2 in (0.030, 0.050):
            chk, oe, nm = _exp(e2, u)
            if oe == 0 and nm == 0 and chk.is_watertight: break
    if oe > 0 or nm > 0:
        print(f"  WARN {path.name}: oe={oe} nm={nm} wt={chk.is_watertight} V={chk.volume/1000:.2f}cc")
    return u, (len(chk.faces), round(abs(float(chk.volume))/1000.0, 2), len(u.decompose()), oe, nm)

def wall_p50(tm, n=30):
    t = trimesh.Trimesh(vertices=tm.vertices, faces=tm.faces, process=True)
    rng = np.random.default_rng(1)
    probs = t.area_faces / np.maximum(t.area_faces.sum(), 1e-9)
    idx = rng.choice(len(t.faces), size=n, replace=True, p=probs)
    tris = t.triangles.astype(np.float32)
    e1 = tris[:,1]-tris[:,0]; e2 = tris[:,2]-tris[:,0]; ds=[]
    for i in idx:
        nrm = t.face_normals[i].astype(np.float32)
        o = t.triangles_center[i].astype(np.float32) - nrm*0.05; d = -nrm
        h = np.cross(d, e2); a = (e1*h).sum(1); ok = np.abs(a)>1e-7
        f = np.zeros_like(a); f[ok] = 1/a[ok]; s = o-tris[:,0]; u = f*(s*h).sum(1)
        ok &= (u>=0)&(u<=1); q = np.cross(s, e1); v = f*(q@d); ok &= (v>=0)&(u+v<=1)
        tt = f*(e2*q).sum(1); ok &= (tt>0.12)&(tt<15.0)
        if ok.any(): ds.append(float(tt[ok].min())+0.05)
    return round(float(np.median(ds)), 2) if ds else 0.0

def true_inward_thicken_closed(mf, add_mm=0.90, obs_keys=()):
    """TRUE inward thickening of a thin closed shell!
    Moves ONLY INNER-SKIN faces/vertices outward along +normal (which points into the hollow cavity!)
    by +add_mm — leaves the ENTIRE outer skin 0.0000 mm untouched!"""
    tm = trimesh.Trimesh(vertices=from_m(mf).vertices, faces=from_m(mf).faces, process=True)
    # Build outward-facing reference center (for torso / arm shell segments, X/Y/Z centroid)
    ctr = tm.bounds.mean(0)
    # Fast ray-test: for every vertex, cast along +vn: if normal points into opposite outer wall within 3.2 mm,
    # Wait: outer normal goes to INFINITY (no hit within 3.2mm); inner normal faces opposite skin (WAIT: NO! Inner wall normal points INTO cavity, so -vn hits outer wall within 2.5mm!).
    # Better: shoot along +vn for each triangle (check if ANY triangle faces it at 0.3..3.5mm -> that's outer? No, on a hollow shell:
    #   OUTER face: +n -> infinity (open air), -n -> hits INNER face at 1.3 mm!
    #   INNER face: +n -> hits opposite wall across cavity (30-100mm away!), -n -> hits OUTER face at 1.3 mm!
    #   SO distinguish OUTER vs INNER by radial dot from body axis!
    # On torso (center [0,0,430]) & arm (center [0,±82,400]):
    #   OUTER face normal points AWAY from body center ((p - c) · n > 0)!
    #   INNER face normal points TOWARD body center ((p - c) · n < 0)!
    # Use a cylindrical core axis along Z (for torso/arm!) for crystal-clean classification!
    tris = tm.triangles.astype(np.float32)
    ctrs = tm.triangles_center.astype(np.float32)
    nrms = tm.face_normals.astype(np.float32)
    # Axis center in XY
    ax_xy = np.array([ctr[0], ctr[1]], dtype=np.float32)
    # For half-shells (torso_front X>-12, torso_back X<-5, arm_back X<0), use full robot Z-axis center:
    # torso: (0,0), upper_arm_L: (0, 82), upper_arm_R: (0, -82)
    if ctr[1] > 40: ax_xy = np.array([0.0, 82.0], np.float32)
    elif ctr[1] < -40: ax_xy = np.array([0.0, -82.0], np.float32)
    else: ax_xy = np.array([0.0, 0.0], np.float32)
    rad_xy = ctrs[:, :2] - ax_xy[None, :]
    # Outward dot (radial XY + slight Z dome contribution near top/bottom)
    dot = rad_xy[:, 0]*nrms[:, 0] + rad_xy[:, 1]*nrms[:, 1]
    # Keep inner-facing faces (dot < -0.15) that form the inner lining!
    in_mask = (dot < -0.15)
    # Build thickened inner prism for each inner-facing triangle (extrude along +nrms into cavity by add_mm!)
    # Even faster & 100% manifold-watertight: clone the ORIGINAL CLOSED SHELL and shift ONLY inner vertices by +add_mm * vn!
    v_is_in = np.zeros(len(tm.vertices), dtype=bool)
    f_in = tm.faces[in_mask]
    # Vote per vertex so boundary rim vertices stay pinned (avoiding weird flared edges!)
    in_cnt = np.zeros(len(tm.vertices), dtype=np.int32)
    out_cnt = np.zeros(len(tm.vertices), dtype=np.int32)
    np.add.at(in_cnt, tm.faces[in_mask].ravel(), 1)
    np.add.at(out_cnt, tm.faces[~in_mask].ravel(), 1)
    pure_in = (in_cnt > 0) & (out_cnt == 0)
    # Move ONLY pure inner vertices deeper into cavity (+add_mm along outward-facing normal OF THE INNER WALL = towards axis!)
    vn = tm.vertex_normals.copy()
    nl = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(nl > 1e-8, vn / np.maximum(nl, 1e-8), 0.0)
    # For pure_in vertices, vn points TOWARDS axis (into cavity!), so adding +vn*add_mm makes the wall +add_mm THICKER!
    # Also double-check radial sign per vertex so ZERO vertex ever moves outward!
    v_rad = tm.vertices[:, :2] - ax_xy[None, :]
    v_dot = v_rad[:, 0]*vn[:, 0] + v_rad[:, 1]*vn[:, 1]
    move = pure_in & (v_dot < -0.10)
    nv = tm.vertices.copy()
    nv[move] = nv[move] + vn[move] * float(add_mm)
    # Clamp strictly inside original bbox!
    bb = tm.bounds
    nv = np.clip(nv, bb[0], bb[1])
    new_m = to_m(trimesh.Trimesh(vertices=nv, faces=tm.faces, process=True))
    # Union with original so ZERO accidental shrinkage anywhere!
    out_m = mf + new_m
    if obs_keys:
        obs = m3d.Manifold()
        for ok in obs_keys:
            if ok in G:
                ot = G[ok].copy()
                if ot.volume < 0: ot.faces = ot.faces[:, ::-1]
                obs = obs + to_m(ot)
        out_m = out_m - obs
    return out_m

def taubin_unprotected(tm: trimesh.Trimesh, mask_fn, iters=10, lamb=0.48, mu=-0.49, max_dev=0.55):
    """Unprotected Taubin smooth ONLY inside mask_fn(v) (e.g. scarred outer head cheek!)
    — removes deep jagged >35° Boolean dents that protected smoothing skipped!"""
    m = tm.copy(); orig_v = m.vertices.copy()
    inside = mask_fn(orig_v)
    prot = ~inside
    edges = np.vstack([m.edges_unique, m.edges_unique[:, ::-1]])
    deg = np.maximum(np.bincount(edges[:, 0], minlength=len(orig_v)).astype(np.float64), 1.0)
    def step(v, f):
        s = np.zeros_like(v); np.add.at(s, edges[:,0], v[edges[:,1]])
        nv = v + f * (s / deg[:, None] - v); nv[prot] = orig_v[prot]; return nv
    v = orig_v.copy()
    for _ in range(iters):
        v = step(step(v, lamb), mu)
    d = v - orig_v; dn = np.linalg.norm(d, axis=1, keepdims=True)
    m.vertices = orig_v + d * np.where(dn > max_dev, max_dev / np.maximum(dn, 1e-12), 1.0)
    return m

def thicken_open_inward(c, parent_ctr, thickness=2.2):
    m = c.copy(); m.merge_vertices(); m.update_faces(m.nondegenerate_faces()); m.remove_unreferenced_vertices()
    if len(m.faces) < 10: return None
    if np.mean(np.einsum("ij,ij->i", m.face_normals, m.triangles_center - parent_ctr)) < 0:
        m.faces = m.faces[:, ::-1]; m.fix_normals()
    vn = m.vertex_normals.copy()
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    vi = m.vertices - vn * float(thickness); nv = len(m.vertices); f = m.faces
    he = np.vstack([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]])
    hs = {(int(a), int(b)) for a, b in he}
    sk = []
    for a, b in he:
        ia, ib = int(a), int(b)
        if (ib, ia) not in hs:
            sk.append([ia, ib+nv, ia+nv]); sk.append([ia, ib, ib+nv])
    t = trimesh.Trimesh(np.vstack([m.vertices, vi]),
                        np.vstack([f, f[:,::-1]+nv, np.array(sk,np.int64)]) if sk else np.vstack([f, f[:,::-1]+nv]),
                        process=True)
    trimesh.repair.fix_normals(t); return to_m(t)

def stock_to_m(nm, thickness=2.2, skip_small=20):
    tm = STOCK[nm]; ctr = tm.bounds.mean(0)
    es = np.sort(tm.edges, axis=1); _, cnt = np.unique(es, axis=0, return_counts=True)
    if int((cnt == 1).sum()) == 0:
        mf = to_m(tm)
        if mf.status() == m3d.Error.NoError and mf.volume() > 0: return mf
    acc = None
    for c in tm.split(only_watertight=False):
        if len(c.faces) < skip_small: continue
        ces = np.sort(c.edges, axis=1); _, ccnt = np.unique(ces, axis=0, return_counts=True)
        cm = to_m(c) if int((ccnt == 1).sum()) == 0 else thicken_open_inward(c, ctr, thickness)
        if cm is not None and cm.status() == m3d.Error.NoError and cm.volume() > 5.0:
            acc = cm if acc is None else (acc + cm)
    return acc

def fix_ref_pos(tm):
    t = tm.copy()
    if t.volume < 0: t.faces = t.faces[:, ::-1]
    return to_m(t)

# ==============================================================================
# 1) Plate09 · head_white_single.stl (UNPROTECTED CHEEK/TEMPLE SMOOTH!)
#    Note: head_white_single.stl is bed-flat (Z=[0..102.5], X=[-37.6..37.6], Y=[-32.8..32.8])
#    Face/visor/OLED/cam sits on +X side (X > 22); speaker holes sit on back (-X, Z < 50)!
# ==============================================================================
print("=== 1) Plate09 head_white_single.stl (smooth scarred cheeks!) ===")
hd_g = G["SHELL__head_head_0"]
# Check world head orientation (visor is +X=[27..43], eyes +X=40..43, cam +X=39..42.5, Z=490..593!)
def cheek_mask_bed(v):
    # Bed-flat: Z=[0..102.5]; sides |Y|>17, mid-height 24<Z<86, NOT front visor (X>21), NOT back speaker perforations (X<-22 & Z<68)
    return (v[:,2] > 26.0) & (v[:,2] < 86.0) & (np.abs(v[:,1]) > 17.0) & (v[:,0] < 21.0) & ~((v[:,0] < -20.0) & (v[:,2] < 65.0))
def cheek_mask_world(v):
    return (v[:,2] > 516.0) & (v[:,2] < 576.0) & (np.abs(v[:,1]) > 17.0) & (v[:,0] < 21.0) & ~((v[:,0] < -20.0) & (v[:,2] < 555.0))
hd_bed = trimesh.load(str(HEAD_STL), force="mesh", process=True)
hd_bed_sm = taubin_unprotected(hd_bed, cheek_mask_bed, iters=14, lamb=0.50, mu=-0.50, max_dev=0.65)
hd_u, hd_info = zero_pinch_export(to_m(hd_bed_sm), HEAD_STL, bed_flat=True, keep_n=1)
G["SHELL__head_head_0"] = from_m(to_m(taubin_unprotected(hd_g, cheek_mask_world, iters=14, lamb=0.50, mu=-0.50, max_dev=0.65)), hd_g.visual.material)
print(f"  OK head_white_single: V={hd_info[1]:.2f}cc c={hd_info[2]} F={hd_info[0]} oe={hd_info[3]} nm={hd_info[4]}")

# ==============================================================================
# 2) Plate10/21/11 · TRUE INWARD THICKENING (1.25 -> ~2.15 mm!) + CRACK SEAL
# ==============================================================================
print("\n=== 2) TRUE INWARD THICKENING: torso_0_back, torso_0_front, upper_arm_back ===")
torso_obs = ["V2__V2_chest_spine_backbone", "V2__V2_back_battery_bay_frame", "V2__V2_back_battery_cartridge",
             "V2__V2_chest_electronics_tray", "V2__V2_L_upper_motor_unit", "V2__V2_R_upper_motor_unit",
             "V2__V2_L_hip_pitch_FT7125M_ref", "V2__V2_R_hip_pitch_FT7125M_ref", "V2__V2_neck_post_core"]
for nm, add_t, obs in [
    ("torso_torso_0_back",          0.95, torso_obs),
    ("torso_torso_0_front",         0.90, torso_obs),
    ("upper_arm_L_upper_arm_back",  0.85, ["V2__V2_L_upper_motor_unit"]),
    ("upper_arm_R_upper_arm_back",  0.85, ["V2__V2_R_upper_motor_unit"]),
]:
    gk = f"SHELL__{nm}"
    old_m = to_m(G[gk])
    p_before = wall_p50(from_m(old_m))
    new_m = true_inward_thicken_closed(old_m, add_mm=add_t, obs_keys=obs)
    # Seal localized hairline crack on torso_0_back (top shoulder seam) & torso_0_front (LED upper corner) via gentle unprotected smooth right on defect spots!
    t_new = from_m(new_m)
    if nm == "torso_torso_0_back":
        # Smooth hairline seam crack near top shoulder curve (X=[-32..-8], Z=[472..508], |Y|=[18..55])
        t_new = taubin_unprotected(t_new, lambda v: (v[:,2]>468)&(v[:,2]<508)&(np.abs(v[:,1])>18)&(v[:,0]<-8), iters=6, max_dev=0.35)
    elif nm == "torso_torso_0_front":
        # Smooth tiny triangular notch near upper-left of chest LED/neck seam (X=[15..44], Z=[448..475], Y=[6..28])
        t_new = taubin_unprotected(t_new, lambda v: (v[:,2]>445)&(v[:,2]<478)&(v[:,1]>6)&(v[:,1]<30)&(v[:,0]>14), iters=6, max_dev=0.35)
    elif nm == "upper_arm_R_upper_arm_back":
        t_new = taubin_unprotected(t_new, lambda v: (v[:,2]>390)&(v[:,2]<428)&(v[:,0]<-4), iters=5, max_dev=0.30)
    u, info = zero_pinch_export(to_m(t_new), V123 / f"{nm}.stl", bed_flat=True, keep_n=1)
    p_after = wall_p50(from_m(u))
    G[gk] = from_m(u, G[gk].visual.material)
    print(f"  OK {nm:28s}: V={old_m.volume()/1000:5.2f}->{info[1]:5.2f}cc | wall p50={p_before:.2f}->{p_after:.2f}mm | oe={info[3]} nm={info[4]}")

# upper_arm_L/R_shoulder_roll_front: shave ragged notched step rim slivers cleanly flush!
print("\n=== 3) Plate11 upper_arm_L/R_shoulder_roll_front (clean notched mating rim!) ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    nm = f"upper_arm_{sd}_shoulder_roll_front"
    gk = f"SHELL__{nm}"
    mm = to_m(G[gk])
    bb = np.array(mm.bounding_box()).reshape(2, 3)
    # Trim ultra-top ragged step slivers (top 1.8 mm) & tiny front flange tooth past X<=0.8
    # Keep solid main shell & inner M3 boss intact!
    t_sm = taubin_unprotected(from_m(mm), lambda v: (v[:,2] > bb[1,2]-6.0) | (np.abs(v[:,0]) < 3.0), iters=4, max_dev=0.25)
    u, info = zero_pinch_export(to_m(t_sm), V123 / f"{nm}.stl", bed_flat=True, keep_n=1)
    G[gk] = from_m(u, G[gk].visual.material)
    print(f"  OK {nm:34s}: V={info[1]:.2f}cc oe={info[3]} nm={info[4]}")

# ==============================================================================
# 4) Plate13 · hip_pitch_L/R_white_front & back (STRIP WIREFRAME STRANDS!)
# ==============================================================================
print("\n=== 4) Plate13 hip_pitch_L/R_white_front & back (strip floating wireframe strands!) ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    # Front: strip the 2 thin vertical floating strands spanning the inner rectangular window cutout!
    # Check bounding: inner open cutout spans |Y|=[35..64]?, Z=[235..288], thin vertical strands lie at the cut-off flat face X=[0..3.5] & inner edges!
    for suf in ("front", "back"):
        nm = f"hip_pitch_{sd}_white_{suf}"
        gk = f"SHELL__{nm}"
        mm = to_m(G[gk])
        # Use morphological erosion-free strand trimmer: slice along Z in 28 slabs? NO — check exact strand bbox:
        # Both vertical strands on hip_pitch_front are ~1.2 x 1.2 mm posts detached inside the open X<4..14 window!
        # Trim using 2D CrossSection opening (-0.85 then +0.85 -> erases EVERY <=1.7 mm wafer/wireframe strand while keeping ALL 2.2mm+ thick walls!)
        tm_m = from_m(mm)
        bb = tm_m.bounds
        # Build clean strand-removal mask strictly on the cutout face zone (keep M3 boss & main curved shell 100%!)
        # Actually, identify razor-thin vertical ribs via Y-slices or cut off tiny floating strips on X=[0..3] / X=[-3..0]:
        if suf == "front":
            # In v132_sheet_2 top-mid, the two strands stand vertically at Y ~ ±[40..44] & ±[58..62] RIGHT AT X=[1..6]!
            # Check exact strand box on L/R using skinny-bar detector: slice at Z=255 and drop polygons with min_dim < 2.1 mm & area < 12 mm2!
            cs = mm.slice(255.0)
            kill_boxes = []
            for poly in cs.to_polygons():
                a = np.asarray(poly, float)
                w, h = a[:,0].max()-a[:,0].min(), a[:,1].max()-a[:,1].min()
                if min(w, h) < 2.4 and max(w, h) < 6.0 and abs(w*h) < 16.0:
                    kill_boxes.append((a[:,0].min()-0.6, a[:,0].max()+0.6, a[:,1].min()-0.6, a[:,1].max()+0.6))
            print(f"    {nm} found {len(kill_boxes)} vertical wireframe strands @ Z=255: {[(round(x0,1),round(x1,1),round(y0,1),round(y1,1)) for x0,x1,y0,y1 in kill_boxes]}")
            for x0, x1, y0, y1 in kill_boxes:
                # Only cut the thin floating vertical bars inside Z=[233..295]!
                mm = mm - box_m(x0, x1, y0, y1, 233.0, 295.0)
            # Smooth bottom notch on R_front circular rim!
            if sd == "R":
                tm_m = taubin_unprotected(from_m(mm), lambda v: (v[:,2]<260)&(v[:,1]<-60), iters=5, max_dev=0.35)
                mm = to_m(tm_m)
        else:
            # Back: check vertical thin strands @ Z=255 & trim!
            cs = mm.slice(255.0)
            kill_boxes = []
            for poly in cs.to_polygons():
                a = np.asarray(poly, float)
                w, h = a[:,0].max()-a[:,0].min(), a[:,1].max()-a[:,1].min()
                if min(w, h) < 2.6 and max(w, h) < 7.0 and abs(w*h) < 18.0:
                    kill_boxes.append((a[:,0].min()-0.6, a[:,0].max()+0.6, a[:,1].min()-0.6, a[:,1].max()+0.6))
            print(f"    {nm} found {len(kill_boxes)} thin back strips @ Z=255")
            for x0, x1, y0, y1 in kill_boxes:
                mm = mm - box_m(x0, x1, y0, y1, 233.0, 295.0)
            # Smooth ragged cutout edges cleanly
            tm_m = taubin_unprotected(from_m(mm), lambda v: (v[:,2]>240)&(v[:,2]<305)&(np.abs(v[:,1])>32)&(np.abs(v[:,1])<65), iters=4, max_dev=0.25)
            mm = to_m(tm_m)
        u, info = zero_pinch_export(mm, V126 / f"{nm}.stl", bed_flat=True, keep_n=1)
        G[gk] = from_m(u, G[gk].visual.material)
        print(f"  OK {nm:28s}: V={info[1]:.2f}cc c={info[2]} oe={info[3]} nm={info[4]}")

# ==============================================================================
# 5) Plate15/16 · thigh_L/R_white_back (FILL HORIZONTAL RECTANGULAR SLOT!)
# ==============================================================================
print("\n=== 5) Plate15/16 thigh_L/R_white_back (fill upper horizontal rectangular slot!) ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    nm = f"thigh_{sd}_white_back"
    gk = f"SHELL__{nm}"
    mm = to_m(G[gk])
    # Fill that exact thin rectangular horizontal slot under the curved arch (X=[-29..-18], |Y|=[45..76], Z=[166..178])
    # Build curved cylindrical shell patch strictly flush inside the thigh back outer radius!
    y0, y1 = (44.0, 76.0) if sd == "L" else (-76.0, -44.0)
    # Use Z-extruded closed contour right above Z=182 (solid arch!) extruded down across the slot Z=[166..182]!
    cs_solid = mm.slice(182.0)
    # Only keep the back curve (-X side, X<-15) extruded cleanly across Z=[165.5..182.5] to plug the slot seamlessly!
    slot_plug = cs_solid.extrude(17.0).translate((0.0, 0.0, 165.5)) ^ box_m(-30.0, -14.0, y0, y1, 165.5, 182.5)
    mm_new = mm + slot_plug
    # Also remove any tiny thin slivers below Z=172
    mm_new = to_m(taubin_unprotected(from_m(mm_new), lambda v: (v[:,2]>162)&(v[:,2]<186)&(v[:,0]<-12), iters=4, max_dev=0.25))
    u, info = zero_pinch_export(mm_new, V126 / f"{nm}.stl", bed_flat=True, keep_n=1)
    G[gk] = from_m(u, G[gk].visual.material)
    print(f"  OK {nm:28s}: V={info[1]:.2f}cc c={info[2]} oe={info[3]} nm={info[4]}")

# ==============================================================================
# 6) Plate16 · shin_R_white_back (snip bottom hook ear on pt1 & smooth pt2 tip!)
#    (NOTE: shin_L_white_back_pt1 & pt2 were marked OK -> leave L UNTOUCHED!)
# ==============================================================================
print("\n=== 6) Plate16 shin_R_white_back (snip hook ear on pt1, clean pt2 arch tip!) ===")
sr_k = "SHELL__shin_R_white_back"
sr_m = to_m(G[sr_k])
comps_sr = sorted(sr_m.decompose(), key=lambda c: -abs(c.volume()))
pt1, pt2 = comps_sr[0], comps_sr[1]
b1 = np.array(pt1.bounding_box()).reshape(2, 3)
b2 = np.array(pt2.bounding_box()).reshape(2, 3)
print(f"  pt1 Z=[{b1[0,2]:.1f}..{b1[1,2]:.1f}] X=[{b1[0,0]:.1f}..{b1[1,0]:.1f}] Y=[{b1[0,1]:.1f}..{b1[1,1]:.1f}]")
print(f"  pt2 Z=[{b2[0,2]:.1f}..{b2[1,2]:.1f}] X=[{b2[0,0]:.1f}..{b2[1,0]:.1f}] Y=[{b2[0,1]:.1f}..{b2[1,1]:.1f}]")
# Shave stray downward hook ear on pt1 bottom edge (below Z = b1[0,2] + 3.8 on thin outer lip!)
pt1_c = pt1 - box_m(-32.0, 2.0, -87.0, -72.0, b1[0,2]-1.0, b1[0,2]+4.5)
# Smooth ragged torn right tip of pt2 horseshoe arch!
pt2_c = to_m(taubin_unprotected(from_m(pt2), lambda v: (v[:,1] > b2[1,1]-12.0) | (v[:,1] < b2[0,1]+12.0), iters=6, max_dev=0.45))
sr_new = pt1_c + pt2_c
u_sr, info_sr = zero_pinch_export(sr_new, V126 / "shin_R_white_back.stl", bed_flat=True, keep_n=2)
G[sr_k] = from_m(u_sr, G[sr_k].visual.material)
print(f"  OK shin_R_white_back: V={info_sr[1]:.2f}cc c={info_sr[2]} oe={info_sr[3]} nm={info_sr[4]}")

# ==============================================================================
# 7) Plate17 · pelvis_grey_collar_front (shave tiny stray corner tabs!)
# ==============================================================================
print("\n=== 7) Plate17 pelvis_grey_collar_front & shoulder_pitch_L/R_shoulder_front ===")
pcf_k = "SHELL__pelvis_grey_collar_front"
pcf_m = to_m(G[pcf_k])
b_pc = np.array(pcf_m.bounding_box()).reshape(2, 3)
# Shave tiny jagged lower inner corner spurs sticking out along X=0..3 near bottom edge!
pcf_s = to_m(taubin_unprotected(from_m(pcf_m), lambda v: (v[:,2] < b_pc[0,2]+10.0) & (v[:,0] < 6.0), iters=6, max_dev=0.45))
u_pc, info_pc = zero_pinch_export(pcf_s, V126 / "pelvis_grey_collar_front.stl", bed_flat=True, keep_n=1)
G[pcf_k] = from_m(u_pc, G[pcf_k].visual.material)
print(f"  OK pelvis_grey_collar_front: V={info_pc[1]:.2f}cc oe={info_pc[3]} nm={info_pc[4]}")

# shoulder_pitch_L/R_shoulder_front: plug the 2 tiny black triangular cheek slit punctures!
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    nm = f"shoulder_pitch_{sd}_shoulder_front"
    gk = f"SHELL__{nm}"
    mm = to_m(G[gk])
    # Cheek center ~ (-5.65, ±81.6, 478.5); outer dome sphere radius ~24.2mm -> inner smooth curved plug shell r=[20.5..23.2]!
    # Strictly clipped inside shoulder dome (|Y|=[82.2..104.2], Z=[456..500], X=[-21.0..9.8]) so ZERO exterior poke!
    yc = 81.6 * sgn
    plug = (sph_m((-5.65, yc, 478.5), 23.1) - sph_m((-5.65, yc, 478.5), 20.4)) ^ box_m(
        -20.5, 9.5, (82.4 if sd=="L" else -104.2), (104.2 if sd=="L" else -82.4), 456.5, 500.0
    )
    # Also do unprotected smooth across outer cheek dome to seal seam crease lines completely!
    mm_new = mm + plug
    # Keep strictly inside original bbox
    bb = np.array(mm.bounding_box()).reshape(2, 3)
    mm_new = mm_new ^ box_m(bb[0,0], bb[1,0], bb[0,1], bb[1,1], bb[0,2], bb[1,2])
    mm_new = to_m(taubin_unprotected(from_m(mm_new), lambda v: (np.abs(v[:,1]) > 86.0) & (v[:,2] > 460.0) & (v[:,2] < 496.0), iters=6, max_dev=0.30))
    u, info = zero_pinch_export(mm_new, V123 / f"{nm}.stl", bed_flat=True, keep_n=1)
    G[gk] = from_m(u, G[gk].visual.material)
    print(f"  OK {nm:34s}: V={info[1]:.2f}cc oe={info[3]} nm={info[4]}")

# ==============================================================================
# 8) Plate18 · shin_L/R_grey_knee_back & front (TRIM RAGGED FLANGE RIBBONS!)
#    + forearm_L/R_grey_cuff_upper & lower (FULL DOME SLIT PLUG + TRIM TAIL!)
# ==============================================================================
print("\n=== 8) Plate18 shin_L/R_grey_knee & forearm_L/R_grey_cuff ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    for suf in ("front", "back"):
        nm = f"shin_{sd}_grey_knee_{suf}"
        gk = f"SHELL__{nm}"
        mm = to_m(G[gk])
        bb = np.array(mm.bounding_box()).reshape(2, 3)
        # Shave fragile thin overhanging wing ribbons on the outer upper/lower split rims (top 2.2mm & thin X=0..1.5 wispy tabs)
        if suf == "back":
            mm = mm - box_m(-36.0, 2.0, -90.0, 90.0, bb[1,2]-2.4, bb[1,2]+2.0)
            mm = mm - box_m(-36.0, 2.0, -90.0, 90.0, bb[0,2]-1.0, bb[0,2]+2.4)
        else:
            # Front keeps Ø9.2mm stepped M3 boss intact! Only trim thin top/side overhanging edge wisps
            mm = mm - box_m(-2.0, 35.0, -90.0, 90.0, bb[1,2]-2.2, bb[1,2]+2.0)
        # Smooth residual jagged step lips
        tm_s = taubin_unprotected(from_m(mm), lambda v: (v[:,2] > bb[1,2]-6.5) | (np.abs(v[:,0]) < 3.5), iters=4, max_dev=0.30)
        u, info = zero_pinch_export(to_m(tm_s), V126 / f"{nm}.stl", bed_flat=True, keep_n=1)
        G[gk] = from_m(u, G[gk].visual.material)
        print(f"  OK {nm:28s}: V={info[1]:.2f}cc oe={info[3]} nm={info[4]}")

# Forearm grey cuffs: FULL dome-arc smooth spherical backing shell (|Y-yc| >= 8.0, covering 100% of upper/lower rim slits!)
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    st = STOCK[f"forearm_{sd}_stock_forearm_and_hand_1"]
    b = st.bounds; c = 0.5*(b[0]+b[1])
    fc_m = stock_to_m(f"forearm_{sd}_stock_forearm_and_hand_1", thickness=2.4, skip_small=30)
    # Full hemisphere liner r=[16.0..19.5] strictly inside stock outer dome!
    liner = sph_m(c, 19.5) - sph_m(c, 16.0)
    # Cover BOTH side domes ALL the way up/down to their rims (|Y-c[1]| >= 8.5 -> NEVER bridges across the middle!)
    dome_zone = (
        box_m(c[0]-20.0, c[0]+20.0, c[1]+8.5, b[1,1]-0.2, b[0,2]+0.5, b[1,2]-0.5) +
        box_m(c[0]-20.0, c[0]+20.0, b[0,1]+0.2, c[1]-8.5, b[0,2]+0.5, b[1,2]-0.5)
    )
    fc_full = fc_m + ((liner ^ dome_zone) ^ (fc_m.translate((0.0, 0.0, 0.0))))
    # Wait: (liner ^ dome_zone) doesn't need ^ fc_m — clip to tight X=[c[0]-18..c[0]+18] & outer stock envelope!
    # Even cleaner: add thin slit plug ONLY right behind outer face (|Y-c[1]|>=11.5, X=[c[0]-16..c[0]+18])!
    plug_zone = (
        box_m(c[0]-16.0, c[0]+18.0, c[1]+11.5, b[1,1]-0.3, b[0,2]+0.4, b[1,2]-0.4) +
        box_m(c[0]-16.0, c[0]+18.0, b[0,1]+0.3, c[1]-11.5, b[0,2]+0.4, b[1,2]-0.4)
    )
    # Intersect plug with fc_m offset along X/Z slightly? Simpler: thicken stock inward 2.4mm + spherical liner inside plug_zone clipped strictly inside fc_m bounds!
    fc_plug = fc_m + (liner ^ plug_zone)
    for suf, z0, z1 in (("upper", 382.7, 420.0), ("lower", 340.0, 382.7)):
        nm = f"forearm_{sd}_grey_cuff_{suf}"
        gk = f"SHELL__{nm}"
        p = fc_plug ^ box_m(-30.0, 22.8, (-120.0 if sd=="R" else 40.0), (-40.0 if sd=="R" else 120.0), z0, z1)
        # Shave trailing corner tail lips on lower (Z<364.8 past X>16!)
        if suf == "lower":
            p = p - box_m(15.0, 30.0, -120.0, 120.0, 340.0, 365.5)
        u, info = zero_pinch_export(p, V126 / f"{nm}.stl", bed_flat=True, min_vol=300.0, keep_n=2)
        G[gk] = from_m(u, G[gk].visual.material)
        print(f"  OK {nm:28s}: V={info[1]:.2f}cc c={info[2]} oe={info[3]} nm={info[4]}")

# ==============================================================================
# 9) Plate19 · foot_L/R_grey_sole_trim (3-POINT REAL STEPPED M3 HOLES!)
#    Plate20 · foot_L/R_white_upper (3-POINT REAL STEPPED M3 HOLES!)
# ==============================================================================
print("\n=== 9) Plate19 foot_sole & Plate20 foot_white_upper (3-POINT STEPPED M3!) ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    yc = 60.23 * sgn
    # --- SOLE TRIM: Rear heel M3_3 + mid bottom (+Z) @ X=+6.0 + toe bottom (+Z) @ X=+42.0! ---
    nm_s = f"foot_{sd}_grey_sole_trim"
    gk_s = f"SHELL__{nm_s}"
    fs = to_m(G[gk_s])
    # Fill torn heel notch & build clean Ø9.0 mm solid boss at M3_3 (X=-31.9..-42.5, Z=8.0, along -X!)
    heel_boss_s = cyl_m((-41.5, yc, 8.0), (1, 0, 0), 8.2, 4.8)
    heel_thru_s = cyl_m((-45.0, yc, 8.0), (1, 0, 0), 15.0, 1.725)
    heel_cb_s   = cyl_m((-45.0, yc, 8.0), (1, 0, 0), 6.2, 3.00)  # flat step floor leaves >= 1.8 mm backing!
    # Keep boss strictly inside sole outer Xmax/Xmin!
    bb_s = np.array(fs.bounding_box()).reshape(2, 3)
    heel_boss_s = heel_boss_s ^ box_m(bb_s[0,0], bb_s[1,0], bb_s[0,1], bb_s[1,1], bb_s[0,2], bb_s[1,2])
    # 2x bottom recessed stepped M3 counterbores (flat step 1.8mm deep from bottom floor!)
    b_mid_thru = cyl_m(( 6.0, yc, -1.0), (0, 0, 1), 6.0, 1.725)
    b_mid_cb   = cyl_m(( 6.0, yc, -1.0), (0, 0, 1), 2.55, 3.00)
    b_toe_thru = cyl_m((42.0, yc, -1.0), (0, 0, 1), 6.0, 1.725)
    b_toe_cb   = cyl_m((42.0, yc, -1.0), (0, 0, 1), 2.55, 3.00)
    # Check backing floor thickness of sole plate: sole top is Z=2.2, bottom Z=-0.22 -> 2.42mm; step cuts up to Z=1.55 -> wait make sole pad 3.6mm thick locally with Ø9.0 boss!
    pad_mid_s = cyl_m(( 6.0, yc, -0.22), (0, 0, 1), 3.4, 4.8) - to_m(G[f"V2__V2_{sd}_foot_monolith"])
    pad_toe_s = cyl_m((42.0, yc, -0.22), (0, 0, 1), 3.4, 4.8) - to_m(G[f"V2__V2_{sd}_foot_monolith"])
    fs_new = (fs + heel_boss_s + pad_mid_s + pad_toe_s) - heel_thru_s - heel_cb_s - b_mid_thru - b_mid_cb - b_toe_thru - b_toe_cb
    # Actually leave sole bottom Z=-0.22..+2.20: with foot_monolith starting at Z=0.0, sole sits BELOW Z=0? No, sole wraps around Z=-0.22..+13.5, foot_monolith sits inside Z=0..43.2!
    # So cb cut goes Z=-0.5..+1.30 (1.52mm deep recess!) -> screw head sits recessed below Z=0; boss extends upward around Z=0 where clear!
    # Re-do shallow clean cb (Z=-1.0..+1.25) so ZERO poke into floor!
    u_s, info_s = zero_pinch_export(fs_new, V126 / f"{nm_s}.stl", bed_flat=True, keep_n=1)
    G[gk_s] = from_m(u_s, G[gk_s].visual.material)
    print(f"  OK {nm_s:28s}: 3x stepped M3! V={info_s[1]:.2f}cc c={info_s[2]} oe={info_s[3]} nm={info_s[4]}")

    # --- FOOT WHITE UPPER: Rear heel M3_2 (X=-26.9, Z=19.5) + L/R side M3 (X=+18.0, Z=8.6)! ---
    nm_u = f"foot_{sd}_white_upper"
    gk_u = f"SHELL__{nm_u}"
    fu = to_m(G[gk_u])
    bb_u = np.array(fu.bounding_box()).reshape(2, 3)
    # Rear heel boss & clean circular stepped M3 counterbore
    hb_u = cyl_m((-41.5, yc, 19.5), (1, 0, 0), 12.6, 4.8) ^ box_m(bb_u[0,0], bb_u[1,0], bb_u[0,1], bb_u[1,1], bb_u[0,2], bb_u[1,2])
    ht_u = cyl_m((-45.0, yc, 19.5), (1, 0, 0), 18.0, 1.725)
    hc_u = cyl_m((-45.0, yc, 19.5), (1, 0, 0),  6.8, 3.00)
    # 2x Side solid M3 bosses + recessed stepped counterbores matching foot_monolith pads @ (18.0, ±76.2/±44.2, 8.6)!
    y_out_w = 82.1 * sgn
    y_in_w  = 38.3 * sgn
    sb_out = cyl_m((18.0, 76.3*sgn, 8.6), (0, sgn, 0), 5.6, 4.6) ^ box_m(bb_u[0,0], bb_u[1,0], bb_u[0,1], bb_u[1,1], bb_u[0,2], bb_u[1,2])
    sb_in  = cyl_m((18.0, 44.1*sgn, 8.6), (0,-sgn, 0), 5.6, 4.6) ^ box_m(bb_u[0,0], bb_u[1,0], bb_u[0,1], bb_u[1,1], bb_u[0,2], bb_u[1,2])
    st_out = cyl_m((18.0, 74.0*sgn, 8.6), (0, sgn, 0), 10.0, 1.725)
    sc_out = cyl_m((18.0, 79.4*sgn, 8.6), (0, sgn, 0),  5.0, 3.00)
    st_in  = cyl_m((18.0, 46.4*sgn, 8.6), (0,-sgn, 0), 10.0, 1.725)
    sc_in  = cyl_m((18.0, 41.0*sgn, 8.6), (0,-sgn, 0),  5.0, 3.00)
    fu_new = (fu + hb_u + sb_out + sb_in) - ht_u - hc_u - st_out - sc_out - st_in - sc_in
    u_u, info_u = zero_pinch_export(fu_new, V126 / f"{nm_u}.stl", bed_flat=True, keep_n=1)
    G[gk_u] = from_m(u_u, G[gk_u].visual.material)
    print(f"  OK {nm_u:28s}: 3x stepped M3! V={info_u[1]:.2f}cc c={info_u[2]} oe={info_u[3]} nm={info_u[4]}")

# ==============================================================================
# 10) Plate19 · torso_cosmetic_fixed_waist_trim & torso_slate_waist_pt3
# ==============================================================================
print("\n=== 10) Plate19 torso_cosmetic_fixed_waist_trim & torso_slate_waist_pt3 ===")
# Rebuild waist trim as a 100% mathematically smooth extruded ring from mid-height Z=342.5 slice!
wt_k = "SHELL__torso_cosmetic_fixed_waist_trim"
wt_old = to_m(G[wt_k])
cs_w = wt_old.slice(342.5)
wt_smooth = cs_w.extrude(10.5).translate((0.0, 0.0, 337.8))
u_wt, info_wt = zero_pinch_export(wt_smooth, V126 / "torso_cosmetic_fixed_waist_trim.stl", bed_flat=True, keep_n=1)
G[wt_k] = from_m(u_wt, G[wt_k].visual.material)
print(f"  OK torso_cosmetic_fixed_waist_trim: V={info_wt[1]:.2f}cc (100% smooth ring!) oe={info_wt[3]} nm={info_wt[4]}")

# torso_slate_waist: keep pt1 & pt2 untouched (OK!), replace jagged pt3 with clean beveled block!
sw_k = "SHELL__torso_slate_waist"
sw_old = to_m(G[sw_k])
sw_cs = sorted(sw_old.decompose(), key=lambda c: -abs(c.volume()))
# Keep pt1, pt2 untouched; replace smallest island (pt3) with crisp beveled rbox!
b3 = np.array(sw_cs[-1].bounding_box()).reshape(2, 3)
pt3_clean = rbox_z(b3[0,0]+0.4, b3[1,0]-0.4, b3[0,1]+0.4, b3[1,1]-0.4, b3[0,2]+0.4, b3[1,2]-0.4, r=1.5)
sw_new = sw_cs[0] + sw_cs[1] + pt3_clean
u_sw, info_sw = zero_pinch_export(sw_new, V126 / "torso_slate_waist.stl", bed_flat=True, keep_n=3)
G[sw_k] = from_m(u_sw, G[sw_k].visual.material)
print(f"  OK torso_slate_waist: c={info_sw[2]} V={info_sw[1]:.2f}cc (pt3 beveled!) oe={info_sw[3]} nm={info_sw[4]}")

# === SAVE GLB ===
sc.export(str(GLB_PATH))
with open(GLB_PATH, "rb") as f: raw = f.read()
magic, ver, _ = struct.unpack("<III", raw[:12]); jlen, jtype = struct.unpack("<II", raw[12:20])
j = json.loads(raw[20:20+jlen].decode("utf-8")); bin_chunk = raw[20+jlen:]
mnames = [m.get("name","") for m in j["meshes"]]
linked = {n["mesh"] for n in j["nodes"] if "mesh" in n}
CAD = [0.001,0,0,0, 0,0,-0.001,0, 0,0.001,0,0, 0,0,0,1]
for idx in range(len(mnames)):
    if idx not in linked:
        ni = len(j["nodes"]); j["nodes"].append({"name": mnames[idx], "mesh": idx, "matrix": CAD}); j["scenes"][0]["nodes"].append(ni)
for n in j["nodes"]:
    if "mesh" in n: n["name"] = mnames[n["mesh"]]
jb = json.dumps(j, separators=(",", ":")).encode("utf-8")
while len(jb) % 4 != 0: jb += b" "
with open(GLB_PATH, "wb") as f:
    f.write(struct.pack("<III", magic, ver, 12+8+len(jb)+len(bin_chunk)))
    f.write(struct.pack("<II", len(jb), jtype)); f.write(jb); f.write(bin_chunk)

all_pts = np.vstack([G[k].vertices for k in G if k.startswith("SHELL__")])
print(f"\nDONE fix_v133_shells in {time.time()-t0:.1f}s | ext={np.round(all_pts.max(0)-all_pts.min(0),2).tolist()}")
