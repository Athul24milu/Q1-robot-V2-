"""Inspect exact bounding boxes of the remaining tiny fastener/foot overlaps between
Q1_V2_NoBowden_Hardware.step and V1 Q1_Editable_Hardware.step."""
import cadquery as cq
from pathlib import Path
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
def load_step(path):
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    r = STEPCAFControl_Reader(); r.SetNameMode(True); r.ReadFile(str(path)); r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); lb = TDF_LabelSequence(); st.GetFreeShapes(lb)
    out = {}
    def g(lbl, loc, nm=""):
        n = TDataStd_Name()
        if not nm and lbl.FindAttribute(TDataStd_Name.GetID_s(), n): nm = n.Get().ToExtString()
        if st.IsAssembly_s(lbl):
            k = TDF_LabelSequence(); st.GetComponents_s(lbl, k)
            for i in range(1, k.Length()+1):
                kl = k.Value(i); knm = ""
                nn = TDataStd_Name()
                if kl.FindAttribute(TDataStd_Name.GetID_s(), nn): knm = nn.Get().ToExtString()
                l2 = loc.Multiplied(st.GetLocation_s(kl)); t = TDF_Label()
                if st.IsReference_s(kl) and st.GetReferredShape_s(kl, t): g(t, l2, knm)
                else: g(kl, l2, knm)
        elif nm: out[nm] = cq.Shape(st.GetShape_s(lbl).Moved(loc))
    for i in range(1, lb.Length()+1): g(lb.Value(i), TopLoc_Location())
    return out

v1 = load_step(ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step")
v2 = load_step(ROOT / "06_Q1_V2_NoBowden_CAD" / "Q1_V2_NoBowden_Hardware.step")
pairs = [
    ("V2_L_knee_universal_carrier", "L_hip_roll_m3_fasteners"),
    ("V2_L_knee_universal_carrier", "L_hip_roll_servo_m3_fasteners"),
    ("V2_L_knee_universal_carrier", "brass_L_hip_roll"),
    ("V2_L_knee_universal_carrier", "cover_screw_L_hip_roll"),
    ("V2_L_knee_DEAO_ref", "L_hip_roll_m3_fasteners"),
    ("V2_L_ankle_universal_carrier", "L_foot_monolith"),
    ("V2_L_ankle_crank_leaf", "L_foot_monolith"),
]
for a, b in pairs:
    inter = v2[a].intersect(v1[b])
    bb = inter.BoundingBox()
    print(f"{a:30s} <-> {b:30s} | vol={sum(s.Volume() for s in inter.Solids()):7.2f} | bb=[{bb.xmin:+.1f},{bb.ymin:+.1f},{bb.zmin:+.1f}]..[{bb.xmax:+.1f},{bb.ymax:+.1f},{bb.zmax:+.1f}]")
    sols = list(inter.Solids())
    if len(sols) <= 8:
        for i, s in enumerate(sols):
            sb = s.BoundingBox()
            print(f"    sol[{i}]: vol={s.Volume():6.2f} X[{sb.xmin:+.1f},{sb.xmax:+.1f}] Y[{sb.ymin:+.1f},{sb.ymax:+.1f}] Z[{sb.zmin:+.1f},{sb.zmax:+.1f}]")
print("\nL_foot_monolith Z/Y top region:")
fb = v1["L_foot_monolith"].BoundingBox()
print(f"  L_foot_monolith bb: X[{fb.xmin:+.1f},{fb.xmax:+.1f}] Y[{fb.ymin:+.1f},{fb.ymax:+.1f}] Z[{fb.zmin:+.1f},{fb.zmax:+.1f}]")
# Check L_foot_monolith Y span at Z=30..40
for z0 in (24, 30, 34, 38):
    bx = cq.Workplane("XY").box(30, 50, 2, centered=False).translate((-15, 35, z0)).val()
    ic = v1["L_foot_monolith"].intersect(bx)
    if ic.Volume() > 0.1:
        ib = ic.BoundingBox()
        print(f"  L_foot_monolith @ Z[{z0},{z0+2}]: X[{ib.xmin:+.1f},{ib.xmax:+.1f}] Y[{ib.ymin:+.1f},{ib.ymax:+.1f}]")
