"""Pinpoint exact intersection bboxes for:
1) L_foot_monolith vs V2_L_ankle_universal_carrier / 625ZZ / axle_5mm (0° & -55°)
2) V2_L_ankle_universal_carrier vs V2_L_knee_universal_carrier (+95° & +130°)
3) Exact raw shell wall distance for V2_L_hip_pitch_*, V2_L_knee_*, V2_L_ankle_* (zero open-seam false positives!)."""
import sys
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

def bb_str(sh):
    b = sh.BoundingBox()
    return f"X[{b.xmin:+.2f},{b.xmax:+.2f}] Y[{b.ymin:+.2f},{b.ymax:+.2f}] Z[{b.zmin:.2f},{b.zmax:.2f}]"

v1 = load_step(ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step")
v2 = load_step(D6 / "Q1_V2_NoBowden_Hardware.step")
p_kp = np.array(AXES["knee_pitch"][0], float); k_u = np.array([0.0, 1.0, 0.0])
p_ap = np.array(AXES["ankle_pitch"][0], float)

ft = v1["L_foot_monolith"]
ac = v2["V2_L_ankle_universal_carrier"]
print("1) L_foot_monolith bbox:", bb_str(ft))
for k in ("V2_L_ankle_universal_carrier", "V2_L_ankle_625ZZ_1_ref", "V2_L_ankle_625ZZ_2_ref", "V2_L_ankle_axle_5mm"):
    inter = v2[k].intersect(ft)
    if inter.Solids():
        print(f"  Static {k} <-> L_foot_monolith ({sum(s.Volume() for s in inter.Solids()):.2f} mm^3): {bb_str(inter)}")
for q in (-55, 23):
    fm = ft.rotate(tuple(p_ap), tuple(p_ap + k_u), q)
    inter = ac.intersect(fm)
    if inter.Solids():
        print(f"  Swept foot q={q:+d}° <-> ankle_carrier ({sum(s.Volume() for s in inter.Solids()):.2f} mm^3): {bb_str(inter)}")

print("\n2) L_ankle_carrier vs L_knee_carrier @ +95° / +130°:")
kc = v2["V2_L_knee_universal_carrier"]
for q in (95, 130):
    am = ac.rotate(tuple(p_kp), tuple(p_kp + k_u), q)
    inter = am.intersect(kc)
    if inter.Solids():
        print(f"  q={q:+d}° ({sum(s.Volume() for s in inter.Solids()):.2f} mm^3): {bb_str(inter)}")

print("\n3) EXACT CLOSED-SLICE CHECK: shin_L@Z35..44 & thigh_L@Z140..158 Y-bounds for 625ZZ housings & spokes:")
groups = load_shell_groups()
def slice_y_at_x(gnames, z, x_lo, x_hi):
    segs = []
    for g in gnames:
        for p in groups[g].parts:
            m = trimesh.Trimesh(p.vertices, p.faces, process=False)
            if m.bounds[0,2] <= z <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(z)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
    if not segs: return None
    pts = np.vstack(segs).reshape(-1, 2)
    sel = pts[(pts[:,0] >= x_lo) & (pts[:,0] <= x_hi)]
    return (float(sel[:,1].min()), float(sel[:,1].max())) if len(sel) else None

for nm, k in [("L_knee_spoke_rod", "V2_L_knee_spoke_rod"), ("L_ankle_spoke_rod_1", "V2_L_ankle_spoke_rod_1"),
              ("L_ankle_spoke_rod_2", "V2_L_ankle_spoke_rod_2"), ("L_knee_carrier", "V2_L_knee_universal_carrier"),
              ("L_ankle_carrier", "V2_L_ankle_universal_carrier"), ("L_hip_pb", "V2_L_hip_pitch_pillow_block")]:
    print(f"  {nm}: {bb_str(v2[k])}")

# Check spoke outer Y vs raw shell Y at every 2 mm Z!
for lbl, k, gns in [("L_knee_spoke_rod", "V2_L_knee_spoke_rod", ["thigh_L"]),
                    ("L_ankle_spoke_rod_1", "V2_L_ankle_spoke_rod_1", ["shin_L"]),
                    ("L_ankle_spoke_rod_2", "V2_L_ankle_spoke_rod_2", ["shin_L", "ankle_L"])]:
    vs, _ = v2[k].tessellate(0.3)
    pts = np.array([[p.x, p.y, p.z] for p in vs], float)
    min_margin = 999.0; worst = None
    for z in np.arange(pts[:,2].min()+0.5, pts[:,2].max()-0.5, 2.0):
        sub = pts[np.abs(pts[:,2] - z) <= 1.2]
        if not len(sub): continue
        yb = slice_y_at_x(gns, float(z), float(sub[:,0].min()-1.0), float(sub[:,0].max()+1.0))
        if yb is None: continue
        margin = float(sub[:,1].min()) - yb[0]
        if margin < min_margin: min_margin = margin; worst = (round(float(z),1), round(float(sub[:,1].min()),2), round(yb[0],2))
    print(f"  RAW MEDIAL CLEARANCE {lbl:20s}: {min_margin:+.2f} mm @ Z={worst[0]} (rod_Y={worst[1]} vs shell_Y={worst[2]})")
