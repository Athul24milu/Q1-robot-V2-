"""List ALL retained V1 parts in the pelvis/hip/upper-thigh zone (Z=200..360) and check exact
geometry, old Bowden couplers/drums/bosses, AND exact hip_roll / hip_pitch joint datums & torques."""
import json, sys
from pathlib import Path
import numpy as np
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

meta = json.loads((D6 / "viewer" / "v2_scene_meta.json").read_text())
v1_kept = [v["label"] for k, v in meta["parts"].items() if k.startswith("V1__")]
print(f"Total V1 kept in viewer: {len(v1_kept)}")
hip_like = [n for n in sorted(v1_kept) if any(w in n.lower() for w in ("hip", "pelvis", "waist", "bowden", "coupler", "brass", "drum", "cover", "pc4", "thigh"))]
print(f"\nHip/pelvis/waist/bowden/coupler V1 parts STILL IN VIEWER ({len(hip_like)}):")
for n in hip_like:
    print(" ", n)

# Load V1 STEP to get exact bboxes of L_hip_roll* and any hip/pelvis/coupler parts
doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
r = STEPCAFControl_Reader(); r.SetNameMode(True); r.ReadFile(str(ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step")); r.Transfer(doc)
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); lb = TDF_LabelSequence(); st.GetFreeShapes(lb)
v1 = {}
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
    elif nm: v1[nm] = cq.Shape(st.GetShape_s(lbl).Moved(loc))
for i in range(1, lb.Length()+1): walk(lb.Value(i), TopLoc_Location())

print("\nExact world bboxes (mm) of kept V1 hip/pelvis/elbow-waist parts (L-side or center):")
for nm in sorted(v1_kept):
    if nm.startswith("R_"): continue
    if nm not in v1: continue
    bb = v1[nm].BoundingBox()
    if bb.zmin < 360 and bb.zmax > 195:
        print(f"  {nm:38s}: X[{bb.xmin:+5.1f},{bb.xmax:+5.1f}] Y[{bb.ymin:+5.1f},{bb.ymax:+5.1f}] Z[{bb.zmin:5.1f},{bb.zmax:5.1f}]")

print("\nJoint axes:")
for j in ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch"):
    p, a = AXES[j]
    print(f"  {j:12s}: p={np.round(p,2).tolist()} a={np.round(a,4).tolist()}")

print("\nQ1_V2_NoBowden.xml hip actuators:")
for ln in (D6 / "Q1_V2_NoBowden.xml").read_text().splitlines():
    if "hip_" in ln and ("position" in ln or "joint " in ln):
        print(" ", ln.strip())

print("\nV2_NOBOWDEN_SIM_VERIFICATION.json:")
print((D6 / "V2_NOBOWDEN_SIM_VERIFICATION.json").read_text()[:1800])
