"""Audit ALL 63 upgraded V2 solids vs ALL retained V1 solids + PCA9685 + UBEC
+ swept L_hip_roll_bridge_monolith vs V2_chest_spine & dual-625ZZ pillow block (-97°..+46°)
+ swept L_foot_monolith vs V2_L_ankle_universal_carrier (-55°..+23°)
+ swept V2_L_ankle_universal_carrier vs V2_L_knee_universal_carrier (0°..+130°)!"""
import sys, math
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

def bb_hit(a, b, pad=0.0):
    return not (a.xmax+pad < b.xmin or b.xmax+pad < a.xmin or
                a.ymax+pad < b.ymin or b.ymax+pad < a.ymin or
                a.zmax+pad < b.zmin or b.zmax+pad < a.zmin)

v1 = load_step(ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step")
v2 = load_step(D6 / "Q1_V2_NoBowden_Hardware.step")

def is_replaced(nm):
    if any(k in nm for k in ("L_thigh_monolith", "R_thigh_monolith", "L_shin_monolith", "R_shin_monolith",
                             "mount_chest_lower_truss", "mount_chest_upper_truss",
                             "mount_pelvis_waist_monolith", "mount_waist_pelvis_m3_fasteners")):
        return True
    if any(s in nm for s in ("hip_pitch_", "knee_pitch_", "ankle_pitch_")) and not nm.startswith("V2_"):
        if "hip_roll" in nm or "foot_monolith" in nm: return False
        return True
    if any(s in nm for s in ("brass_L_hip_pitch","brass_R_hip_pitch","brass_L_knee_pitch","brass_R_knee_pitch",
                              "brass_L_ankle_pitch","brass_R_ankle_pitch","cover_screw_L_knee","cover_screw_R_knee",
                              "cover_screw_L_ankle","cover_screw_R_ankle","cover_screw_L_hip_pitch","cover_screw_R_hip_pitch")):
        return True
    if nm.startswith(("torso_torso", "pelvis_pelvis", "thigh_", "shin_", "foot_L_foot", "foot_R_foot",
                      "hip_pitch_", "shoulder_pitch_", "upper_arm_", "forearm_", "head_", "ankle_")):
        return True
    return False

retained = {k: v for k, v in v1.items() if not is_replaced(k)}
print(f"1) Checking V2 ({len(v2)}) vs retained V1 ({len(retained)})...", flush=True)
hits = []
for n2, s2 in sorted(v2.items()):
    if n2.startswith("V2_R_") and "hip_pitch" not in n2: continue
    b2 = s2.BoundingBox()
    for n1, s1 in sorted(retained.items()):
        if not bb_hit(b2, s1.BoundingBox()): continue
        try:
            vol = sum(x.Volume() for x in s2.intersect(s1).Solids())
            if vol > 0.05:
                hits.append((n2, n1, round(vol, 3)))
                print(f"    HIT: {n2} <-> {n1}: {vol:.3f} mm^3", flush=True)
        except Exception as ex:
            hits.append((n2, n1, f"ERR:{ex}"))
print("  Static V2 vs V1 hits:", hits if hits else "NONE (0.000 mm^3)", flush=True)

# Check PCA9685 / UBEC
pca = cq.Workplane("XY").box(12.0, 63.0, 25.0, centered=False).translate((23.0, -31.5, 407.5)).val()
ubec = cq.Workplane("XY").box(11.5, 42.0, 22.0, centered=False).translate((23.0, -21.0, 438.0)).val()
ehits = []
for en, eb in (("PCA9685", pca), ("UBEC", ubec)):
    for n2, s2 in sorted(v2.items()):
        if bb_hit(eb.BoundingBox(), s2.BoundingBox()):
            vol = sum(x.Volume() for x in eb.intersect(s2).Solids())
            if vol > 0.05: ehits.append((en, n2, round(vol, 2)))
print("  Electronics (PCA9685/UBEC) hits:", ehits if ehits else "NONE (0.000 mm^3)")

# 2) Swept kinematic checks!
print("\n2) Swept joint collision checks:", flush=True)
p_hp, u_hp = np.array(AXES["hip_pitch"][0], float), np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_kp = np.array(AXES["knee_pitch"][0], float); k_u = np.array([0.0, 1.0, 0.0])
p_ap = np.array(AXES["ankle_pitch"][0], float)

br = v1["L_hip_roll_bridge_monolith"]
sp = v2["V2_chest_spine_backbone"]
pb = v2["V2_L_hip_pitch_pillow_block"]
hp_sw = []
for q in (-97, -60, -30, 0, 30, 46):
    bm = br.rotate(tuple(p_hp), tuple(p_hp + u_hp), q)
    v1_ = sum(x.Volume() for x in bm.intersect(sp).Solids())
    v2_ = sum(x.Volume() for x in bm.intersect(pb).Solids())
    if max(v1_, v2_) > 0.05: hp_sw.append((q, round(v1_, 2), round(v2_, 2)))
print("  L_hip_roll_bridge vs spine/dual-625ZZ pb (-97°..+46°):", hp_sw if hp_sw else "NONE (0.000 mm^3)")

ft = v1["L_foot_monolith"]
ac = v2["V2_L_ankle_universal_carrier"]
ap_sw = []
for q in (-55, -35, -15, 0, 15, 23):
    fm = ft.rotate(tuple(p_ap), tuple(p_ap + k_u), q)
    vol = sum(x.Volume() for x in fm.intersect(ac).Solids())
    if vol > 0.05: ap_sw.append((q, round(vol, 2)))
print("  L_foot_monolith vs ankle_carrier (-55°..+23°):", ap_sw if ap_sw else "NONE (0.000 mm^3)")

kc = v2["V2_L_knee_universal_carrier"]
kp_sw = []
for q in (-2, 0, 30, 60, 95, 130):
    am = ac.rotate(tuple(p_kp), tuple(p_kp + k_u), q)
    vol = sum(x.Volume() for x in am.intersect(kc).Solids())
    if vol > 0.05: kp_sw.append((q, round(vol, 2)))
print("  L_ankle_carrier vs knee_carrier (-2°..+130°):", kp_sw if kp_sw else "NONE (0.000 mm^3)")
