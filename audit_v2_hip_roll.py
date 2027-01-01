"""Audit brand-new V2 hip_roll gimbal:
1) Swept hip_pitch (-97°..+46°) of V2_L_hip_roll_pelvis_yoke vs spine & dual-625ZZ pillow block!
2) Swept hip_roll (-5°..+8.5°) of V2_L_hip_roll_thigh_cradle + servo vs V2_L_hip_roll_pelvis_yoke!
3) Exact raw-shell cavity check against hip_pitch_L + thigh_L + pelvis (NO ConvexHull!)."""
import sys, math
from pathlib import Path
import numpy as np
import trimesh
import cadquery as cq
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
from mujoco_xml_builder import AXES
from stock_shell_envelope import load_shell_groups

def load_step(path):
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    r = STEPCAFControl_Reader(); r.SetNameMode(True); r.ReadFile(str(path)); r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); lb = TDF_LabelSequence(); st.GetFreeShapes(lb)
    out = {}
    def walk(lbl, loc, nm=""):
        n = TDataStd_Name()
        if not nm and lbl.FindAttribute(TDataStd_Name.GetID_s(), n): nm = n.Get().ToExtString()
        if st.IsAssembly_s(lbl):
            kids = TDF_LabelSequence(); st.GetComponents_s(lbl, kids)
            for i in range(1, kids.Length()+1):
                kl = kids.Value(i); knm = ""
                nn = TDataStd_Name()
                if kl.FindAttribute(TDataStd_Name.GetID_s(), nn): knm = nn.Get().ToExtString()
                l2 = loc.Multiplied(st.GetLocation_s(kl)); t = TDF_Label()
                if st.IsReference_s(kl) and st.GetReferredShape_s(kl, t): walk(t, l2, knm)
                else: walk(kl, l2, knm)
        elif nm: out[nm] = cq.Shape(st.GetShape_s(lbl).Moved(loc))
    for i in range(1, lb.Length()+1): walk(lb.Value(i), TopLoc_Location())
    return out

v2 = load_step(D6 / "Q1_V2_NoBowden_Hardware.step")
p_hp, u_hp = np.array(AXES["hip_pitch"][0], float), np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hr = np.array(AXES["hip_roll"][0], float)

print("1) V2_L_hip_roll_* bounding boxes & solid counts:")
for k in sorted(v2):
    if "L_hip_roll" in k:
        b = v2[k].BoundingBox()
        print(f"  {k:32s}: sol={len(v2[k].Solids())} val={int(v2[k].isValid())} | X[{b.xmin:+5.1f},{b.xmax:+5.1f}] Y[{b.ymin:+5.1f},{b.ymax:+5.1f}] Z[{b.zmin:5.1f},{b.zmax:5.1f}]")

print("\n2) Swept hip_pitch (-97°..+46°): V2_L_hip_roll_pelvis_yoke vs spine / monolithic pelvis dual-625ZZ cradle:")
yk = v2["V2_L_hip_roll_pelvis_yoke"]; sp = v2["V2_chest_spine_backbone"]; pb = v2["V2_pelvis_dual_625zz_cradle"]
hp_hits = []
for q in (-97, -60, -30, 0, 30, 46):
    ym = yk.rotate(tuple(p_hp), tuple(p_hp + u_hp), q)
    v1 = sum(s.Volume() for s in ym.intersect(sp).Solids())
    v2_ = sum(s.Volume() for s in ym.intersect(pb).Solids())
    if max(v1, v2_) > 0.05: hp_hits.append((q, round(v1,2), round(v2_,2)))
print("  Hits:", hp_hits if hp_hits else "NONE (0.000 mm^3)")
print(f"  V2_pelvis_dual_625zz_cradle: sol={len(pb.Solids())} val={int(pb.isValid())} vol={pb.Volume():.1f}")

print("\n3) Swept hip_roll (-5°..+8.5°): thigh_cradle + servo + idler vs pelvis_yoke + horn:")
cr = v2["V2_L_hip_roll_thigh_cradle"]; sv = v2["V2_L_hip_roll_servo_ref"]; hn = v2["V2_L_hip_roll_horn_disc"]
hr_hits = []
for q in (-5.0, -2.5, 0.0, 4.0, 8.5):
    crm = cr.rotate(tuple(p_hr), tuple(p_hr + np.array([1,0,0])), q)
    svm = sv.rotate(tuple(p_hr), tuple(p_hr + np.array([1,0,0])), q)
    v_cy = sum(s.Volume() for s in crm.intersect(yk).Solids())
    v_sy = sum(s.Volume() for s in svm.intersect(yk).Solids())
    v_ch = sum(s.Volume() for s in crm.intersect(hn).Solids())
    if max(v_cy, v_sy, v_ch) > 0.05: hr_hits.append((q, round(v_cy,2), round(v_sy,2), round(v_ch,2)))
print("  Hits:", hr_hits if hr_hits else "NONE (0.000 mm^3)")

print("\n4) Raw shell bounds check (hip_pitch_L + thigh_L) vs new V2 hip_roll parts:")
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

tbl = {}
for z in range(218, 304, 2):
    p = sl(["hip_pitch_L", "thigh_L", "pelvis"], float(z))
    if p is not None: tbl[z] = p

for k in ("V2_pelvis_dual_625zz_cradle", "V2_chest_front_brace", "V2_L_hip_roll_pelvis_yoke", "V2_L_hip_roll_thigh_cradle", "V2_L_hip_roll_horn_disc", "V2_L_hip_roll_625ZZ_ref", "V2_L_hip_roll_servo_ref"):
    vs, _ = v2[k].tessellate(0.5)
    pts = np.array([[v.x, v.y, v.z] for v in vs], float)
    worst_x = 999.0; worst_y = 999.0; wp = None
    for z in range(220, 410, 4):
        sub = pts[np.abs(pts[:,2] - z) <= 2.2]
        if not len(sub): continue
        if "chest_front_brace" in k:
            sh = sl(["torso", "pelvis"], float(z))
            if sh is None: continue
        elif "pelvis_dual" in k:
            sh = sl(["pelvis"], float(z))
            if sh is None: continue
        else:
            if z not in tbl: continue
            sh = tbl[z]
            if "pelvis_yoke" in k:
                sub = sub[sub[:,1] >= 35.0]
                if not len(sub): continue
        gx = min(float(sh[:,0].max() - sub[:,0].max()), float(sub[:,0].min() - sh[:,0].min()))
        gy = min(float(sh[:,1].max() - sub[:,1].max()), float(sub[:,1].min() - sh[:,1].min()))
        if gx < worst_x: worst_x = gx; wp = (z, round(float(sub[:,0].min()),1), round(float(sub[:,0].max()),1), round(float(sh[:,0].min()),1), round(float(sh[:,0].max()),1))
        if gy < worst_y: worst_y = gy
    print(f"  {k:30s}: X_margin={worst_x:+5.2f}mm {wp} | Y_margin={worst_y:+5.2f}mm")

# Also check PCA9685 (23..35, -31.5..31.5, 407.5..432.5) vs V2_chest_front_brace!
pca = cq.Workplane("XY").box(12.0, 63.0, 25.0, centered=False).translate((23.0, -31.5, 407.5)).val()
ubec = cq.Workplane("XY").box(11.5, 42.0, 22.0, centered=False).translate((23.0, -21.0, 438.0)).val()
fb = v2["V2_chest_front_brace"]
print("  PCA9685 vs front_brace:", sum(s.Volume() for s in fb.intersect(pca).Solids()), "mm^3 | UBEC:", sum(s.Volume() for s in fb.intersect(ubec).Solids()), "mm^3")
