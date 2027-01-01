import json, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
import manifold3d as m3d

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
STL = D6 / "printable_stls"
SH = D6 / "printable_stls_shells"
V123 = SH / "05_V123_HiddenFlangeM3_Exact_Q1"
V126 = SH / "07_V126_Exact_Stock_Q1_Shells_2pc"
HEAD = SH / "01_White_Shells_2pc" / "head_white_single.stl"
sc = trimesh.load(str(D6 / "viewer" / "q1_v2_nobowden.glb"), force="scene")
G = sc.geometry

# 1. Check if any backup spine exists (in bambu_v131_check or bambu_v130_check or git!)
print("=== 1) CHECK FOR PRE-v132 SPINE BACKUP ===")
for p in sorted(Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch").glob("*v131*/*Plate01*")):
    print("  found:", p)
for p in sorted(Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch").glob("*v130*/*Plate01*")):
    print("  found:", p)
for p in sorted(Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch").glob("*/*spine*.stl")):
    print("  stl:", p)
for p in sorted(D6.glob("**/V2_chest_spine*.stl")):
    print("  v2 stl:", p, p.stat().st_size)

# Also check exact spine FT7125M mount coordinates!
for k in sorted(G.keys()):
    if "FT7125M" in k or "spine" in k:
        print(f"  {k:44s} V={abs(G[k].volume)/1000:6.2f}cc b={np.round(G[k].bounds,1).tolist()}")

# 2. Check V2_L/R_foot_monolith solid regions for extra sole & upper-foot M3 mounting screws!
print("\n=== 2) FOOT MONOLITH L SOLID ZONES FOR EXTRA M3 SCREWS ===")
fm = G["V2__V2_L_foot_monolith"]
print("  fm bounds:", np.round(fm.bounds, 1).tolist())
fwu = G["SHELL__foot_L_white_upper"]
fst = G["SHELL__foot_L_grey_sole_trim"]
print("  foot_white_upper bounds:", np.round(fwu.bounds, 1).tolist())
print("  foot_grey_sole bounds:  ", np.round(fst.bounds, 1).tolist())
# Slice foot_monolith at Z=3.0 (just above sole) and Z=10.0 (mid side walls) to pick rock-solid M3 spots!
def to_m(t):
    me = m3d.Mesh(np.ascontiguousarray(t.vertices, np.float32), np.ascontiguousarray(t.faces, np.uint32))
    me.merge(); return m3d.Manifold(me)
fmm = to_m(fm)
for z in [3.0, 5.0, 8.0, 12.0]:
    cs = fmm.slice(z)
    if not cs.is_empty():
        ps = cs.to_polygons()
        print(f"  fm Z={z:4.1f}: area={cs.area():6.1f} n={len(ps)}", [(round(float(np.array(p)[:,0].min()),1), round(float(np.array(p)[:,0].max()),1), round(float(np.array(p)[:,1].min()),1), round(float(np.array(p)[:,1].max()),1)) for p in ps[:3]])

# 3. Check forearm_L_grey_cuff slit exact coordinates on stock!
with zipfile.ZipFile(ROOT / r"01_Reference_Models\Q1_594mm_Stock_Shell.3mf") as z:
    r3 = ET.fromstring(z.read("3D/3dmodel.model"))
ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
def load_st(nm):
    for o in r3.findall(".//m:object", ns):
        if o.attrib.get("name") == nm:
            me = o.find("m:mesh", ns)
            return trimesh.Trimesh(np.array([[float(v.attrib["x"]),float(v.attrib["y"]),float(v.attrib["z"])] for v in me.findall("./m:vertices/m:vertex",ns)]),
                                   np.array([[int(t.attrib["v1"]),int(t.attrib["v2"]),int(t.attrib["v3"])] for t in me.findall("./m:triangles/m:triangle",ns)]), process=True)

fc = load_st("forearm_L_stock_forearm_and_hand_1")
print("\n=== 3) FOREARM_L GREY CUFF DOME CENTER & BOUNDARY ===")
print("  bounds:", np.round(fc.bounds, 2).tolist(), "ctr:", np.round(fc.bounds.mean(0), 2).tolist())
fc_cur = G["SHELL__forearm_L_grey_cuff_upper"]
# Check where open slit is by checking thin cross-sections!
fcm = to_m(fc_cur)
for z in [385, 390, 395, 398]:
    cs = fcm.slice(z)
    if not cs.is_empty():
        ps = cs.to_polygons()
        print(f"  upper Z={z}: n_poly={len(ps)} area={cs.area():.1f}")

# 4. Check head_white_single sharp edges on exterior cheek!
print("\n=== 4) HEAD_WHITE_SINGLE CHEEK SCAR VERTICES ===")
hd = trimesh.load(str(HEAD), force="mesh", process=True)
ang = hd.face_adjacency_angles
se = hd.face_adjacency_edges[ang > np.radians(35.0)]
pts = hd.vertices[se.ravel()]
# Look at bed-flat head (front faces +X or -X? check eye/cam/speaker!)
print("  head bounds:", np.round(hd.bounds, 1).tolist(), "sharp_edges(>35deg):", len(se))
# Print count of sharp edges in mid-height cheek bands (avoiding bottom neck Z<18, visor face, speaker holes!)
mid = pts[(pts[:,2] > 28) & (pts[:,2] < 78)]
# Bin by XY octant
for lbl, m in [
    ("+Y side", (mid[:,1] > 18)),
    ("-Y side", (mid[:,1] < -18)),
    ("top dome", (pts[:,2] > 78)),
]:
    print(f"  {lbl}: {m.sum()} sharp edge verts")

# 5. Check hip_pitch_L/R_white_front/back wireframe strand coords!
print("\n=== 5) HIP_PITCH_L_WHITE_FRONT/BACK THIN STRANDS ===")
for nm in ["hip_pitch_L_white_front", "hip_pitch_L_white_back", "hip_pitch_R_white_front", "hip_pitch_R_white_back"]:
    m = G[f"SHELL__{nm}"]
    print(f"  {nm:28s} b={np.round(m.bounds,1).tolist()}")

# 6. Check thigh_L/R_white_back inner slot coords!
print("\n=== 6) THIGH_L_WHITE_BACK INNER SLOT ===")
tb = G["SHELL__thigh_L_white_back"]
tbm = to_m(tb)
for z in [160, 170, 180, 190, 200, 210]:
    cs = tbm.slice(float(z))
    if not cs.is_empty():
        ps = cs.to_polygons()
        print(f"  Z={z}: n_poly={len(ps)} area={cs.area():.1f}")

# 7. Check upper_arm_L_upper_arm_back crack & torso_0_back crack & pelvis_yoke bottom rim!
print("\n=== 7) UPPER_ARM_BACK WALL THICKNESS (NEW v132!) ===")
for pat in ["upper_arm_L_upper_arm_back.stl", "upper_arm_R_upper_arm_back.stl", "torso_torso_0_back.stl", "torso_torso_0_front.stl"]:
    tm = trimesh.load(str(V123 / pat), force="mesh", process=True)
    rng = np.random.default_rng(1)
    probs = tm.area_faces / np.maximum(tm.area_faces.sum(), 1e-9)
    idx = rng.choice(len(tm.faces), size=30, replace=True, p=probs)
    tris = tm.triangles.astype(np.float32)
    e1 = tris[:,1]-tris[:,0]; e2 = tris[:,2]-tris[:,0]; ds=[]
    for i in idx:
        nrm = tm.face_normals[i].astype(np.float32)
        o = tm.triangles_center[i].astype(np.float32) - nrm*0.05; d = -nrm
        h = np.cross(d, e2); a = (e1*h).sum(1); ok = np.abs(a)>1e-7
        f = np.zeros_like(a); f[ok] = 1/a[ok]; s = o-tris[:,0]; u = f*(s*h).sum(1)
        ok &= (u>=0)&(u<=1); q = np.cross(s, e1); v = f*(q@d); ok &= (v>=0)&(u+v<=1)
        t = f*(e2*q).sum(1); ok &= (t>0.12)&(t<15.0)
        if ok.any(): ds.append(float(t[ok].min())+0.05)
    print(f"  {pat:34s}: p10/p50/p90 = {np.round(np.percentile(ds, [10,50,90]), 2).tolist()} mm")

# 8. Check torso_slate_waist_pt3 bounds & shape
pt3 = trimesh.load(str(D6 / "viewer" / "plate_parts" / "Plate19_07_torso_slate_waist_pt3.stl"), force="mesh")
print("\n=== 8) torso_slate_waist_pt3 ===")
print("  ext:", np.round(pt3.extents, 2).tolist(), "V:", round(abs(pt3.volume)/1000, 3), "cc")

# 9. Check shoulder_pitch_L/R_shoulder_front stock bounds & cheek center
sp = G["SHELL__shoulder_pitch_L_shoulder_front"]
print("\n=== 9) shoulder_pitch_L_shoulder_front ===")
print("  b:", np.round(sp.bounds, 2).tolist(), "ctr:", np.round(sp.bounds.mean(0), 2).tolist())

# 10. Check foot_L_white_upper & sole_trim existing M3 hole positions!
for k in sorted(G.keys()):
    if "L_foot_brass" in k:
        print(f"  {k:46s} b={np.round(G[k].bounds, 1).tolist()}")
