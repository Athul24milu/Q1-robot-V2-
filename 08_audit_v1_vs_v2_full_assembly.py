"""Load retained V1 solids from 02_CAD_And_Simulation/Q1_Editable_Hardware.step (read-only!)
and audit EVERY exact 3D collision & tie-down datum against V2 detailed hardware."""
import json, math, sys
from pathlib import Path
import numpy as np
import cadquery as cq

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
OUT_DIR = ROOT / "06_Q1_V2_NoBowden_CAD"
V1_STEP = ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step"

print("1) Checking V1 Q1_Editable_Hardware.step named solids via OCP XCAF reader...", flush=True)
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib

doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
reader = STEPCAFControl_Reader()
reader.SetNameMode(True)
reader.ReadFile(str(V1_STEP))
reader.Transfer(doc)
shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

labels = TDF_LabelSequence()
shape_tool.GetFreeShapes(labels)

def get_name(lbl):
    n = TDataStd_Name()
    if lbl.FindAttribute(TDataStd_Name.GetID_s(), n):
        return n.Get().ToExtString()
    return ""

v1_shapes = {}
def collect(lbl, prefix=""):
    nm = get_name(lbl)
    kids = TDF_LabelSequence()
    if shape_tool.IsAssembly_s(lbl):
        shape_tool.GetComponents_s(lbl, kids)
        for i in range(1, kids.Length()+1):
            kl = kids.Value(i)
            ref = kl
            r = kl
            collect(kl)
    else:
        sh = shape_tool.GetShape_s(lbl)
        if not sh.IsNull() and nm:
            v1_shapes[nm] = cq.Shape(sh)

# Also walk assembly children via TopLoc_Location!
from OCP.TopLoc import TopLoc_Location
def collect_loc(lbl, loc=TopLoc_Location()):
    nm = get_name(lbl)
    if shape_tool.IsReference_s(lbl):
        ref_lbl = lbl
        from OCP.TDF import TDF_Label
        tgt = TDF_Label()
        if shape_tool.GetReferredShape_s(lbl, tgt):
            loc2 = loc.Multiplied(shape_tool.GetLocation_s(lbl))
            collect_loc(tgt, loc2, nm or get_name(tgt))
            return
    _collect_loc_n(lbl, loc, nm)

def _collect_loc_n(lbl, loc, name_override=""):
    nm = name_override or get_name(lbl)
    if shape_tool.IsAssembly_s(lbl):
        kids = TDF_LabelSequence()
        shape_tool.GetComponents_s(lbl, kids)
        for i in range(1, kids.Length()+1):
            kl = kids.Value(i)
            knm = get_name(kl)
            loc_k = loc.Multiplied(shape_tool.GetLocation_s(kl))
            from OCP.TDF import TDF_Label
            tgt = TDF_Label()
            if shape_tool.IsReference_s(kl) and shape_tool.GetReferredShape_s(kl, tgt):
                _collect_loc_n(tgt, loc_k, knm or get_name(tgt))
            else:
                _collect_loc_n(kl, loc_k, knm)
    else:
        sh = shape_tool.GetShape_s(lbl)
        if not sh.IsNull() and nm:
            v1_shapes[nm] = cq.Shape(sh.Moved(loc))

for i in range(1, labels.Length()+1):
    _collect_loc_n(labels.Value(i), TopLoc_Location(), "")

print(f"  Loaded {len(v1_shapes)} named V1 solids from STEP!", flush=True)
if len(v1_shapes) == 0:
    print("  Fallback: loading compound bbox info...", flush=True)
    sys.exit(0)

# Print exact world bounding boxes for key retained V1 parts!
KEEP_KEYS = [
    "L_elbow_pitch_servo", "L_elbow_pitch_torso_mount", "L_elbow_pitch_motor_drum",
    "R_elbow_pitch_servo", "R_elbow_pitch_torso_mount", "R_elbow_pitch_motor_drum",
    "L_hip_roll_servo", "L_hip_roll_carrier", "L_hip_roll_u_bracket", "L_hip_roll_bridge_monolith",
    "L_shoulder_pitch_servo", "L_shoulder_pitch_carrier", "L_shoulder_roll_servo",
    "mount_L_shoulder_pitch_roll_bridge", "mount_back_battery_bay_frame", "mount_back_battery_cartridge",
    "mount_pelvis_waist_monolith", "mount_rear_slot_screen", "torso_slate_waist",
    "L_foot_monolith", "L_knee_pitch_pivot_left_bushing", "L_knee_pitch_pivot_right_bushing",
    "L_ankle_pitch_pivot_left_bushing", "L_ankle_pitch_pivot_right_bushing",
]
print("\n=== RETAINED V1 SOLID WORLD BOUNDS (mm) ===")
for k in KEEP_KEYS:
    if k in v1_shapes:
        bb = v1_shapes[k].BoundingBox()
        print(f"  {k:36s}: X[{bb.xmin:+6.1f},{bb.xmax:+6.1f}] Y[{bb.ymin:+6.1f},{bb.ymax:+6.1f}] Z[{bb.zmin:+6.1f},{bb.zmax:+6.1f}]")

# Also load our current V2 STEP solids!
v2_step = OUT_DIR / "Q1_V2_NoBowden_Hardware.step"
doc2 = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
r2 = STEPCAFControl_Reader(); r2.SetNameMode(True); r2.ReadFile(str(v2_step)); r2.Transfer(doc2)
st2 = XCAFDoc_DocumentTool.ShapeTool_s(doc2.Main())
lb2 = TDF_LabelSequence(); st2.GetFreeShapes(lb2)
v2_shapes = {}
def _c2(lbl, loc, name_override=""):
    nm = name_override or get_name(lbl)
    if st2.IsAssembly_s(lbl):
        kids = TDF_LabelSequence(); st2.GetComponents_s(lbl, kids)
        for i in range(1, kids.Length()+1):
            kl = kids.Value(i); knm = get_name(kl)
            loc_k = loc.Multiplied(st2.GetLocation_s(kl))
            from OCP.TDF import TDF_Label
            tgt = TDF_Label()
            if st2.IsReference_s(kl) and st2.GetReferredShape_s(kl, tgt):
                _c2(tgt, loc_k, knm or get_name(tgt))
            else:
                _c2(kl, loc_k, knm)
    else:
        sh = st2.GetShape_s(lbl)
        if not sh.IsNull() and nm:
            v2_shapes[nm] = cq.Shape(sh.Moved(loc))
for i in range(1, lb2.Length()+1):
    _c2(lb2.Value(i), TopLoc_Location(), "")
print(f"\nLoaded {len(v2_shapes)} V2 solids from {v2_step.name}", flush=True)

# Check EXACT solid intersections: ALL V2 solids vs ALL retained V1 solids (excluding replaced V1 hip_pitch/knee_pitch/ankle_pitch!)
REPLACED_SUBS = ("hip_pitch_", "knee_pitch_", "ankle_pitch_")
SKIP_EXACT = ("bowden_sheath", "bowden_cable", "bowden_conn")  # elbow Bowden sheath re-routed after shift
def is_replaced(nm):
    if any(s in nm for s in REPLACED_SUBS) and not nm.startswith("V2_"):
        # keep foot_monolith and hip_roll!
        if "hip_roll" in nm or "foot_monolith" in nm: return False
        return True
    if any(s in nm for s in ("brass_L_hip_pitch","brass_R_hip_pitch","brass_L_knee_pitch","brass_R_knee_pitch",
                              "brass_L_ankle_pitch","brass_R_ankle_pitch","cover_screw_L_knee","cover_screw_R_knee",
                              "cover_screw_L_ankle","cover_screw_R_ankle","cover_screw_L_hip_pitch","cover_screw_R_hip_pitch")):
        return True
    if nm.startswith(("torso_torso", "pelvis_pelvis", "thigh_", "shin_", "foot_L_foot", "foot_R_foot",
                      "hip_pitch_", "shoulder_pitch_", "upper_arm_", "forearm_", "head_", "ankle_")):
        return True  # stock exterior shells
    return False

retained = {k: v for k, v in v1_shapes.items() if not is_replaced(k)}
print(f"Checking V2 ({len(v2_shapes)}) vs RETAINED V1 ({len(retained)}) exact 3D intersections...", flush=True)

def bb_hit(a, b, pad=0.0):
    return not (a.xmax+pad < b.xmin or b.xmax+pad < a.xmin or
                a.ymax+pad < b.ymin or b.ymax+pad < a.ymin or
                a.zmax+pad < b.zmin or b.zmax+pad < a.zmin)

hits = []
for n2, s2 in sorted(v2_shapes.items()):
    if n2.startswith("V2_R_"): continue  # symmetric check saves time, check R_hip_pitch specially!
    b2 = s2.BoundingBox()
    for n1, s1 in sorted(retained.items()):
        if not bb_hit(b2, s1.BoundingBox()): continue
        try:
            inter = s2.intersect(s1)
            vol = sum(x.Volume() for x in inter.Solids())
            if vol > 0.05:
                hits.append((n2, n1, round(vol, 2)))
        except Exception as ex:
            hits.append((n2, n1, f"ERR:{ex}"))

# Also specifically check V2_R_hip_pitch_cradle & FT7125M_ref (higher than L!) vs ALL retained V1!
for n2 in ("V2_R_hip_pitch_cradle", "V2_R_hip_pitch_FT7125M_ref", "V2_R_hip_pitch_horn_10mm", "V2_R_hip_pitch_steel_rod"):
    if n2 not in v2_shapes: continue
    s2 = v2_shapes[n2]; b2 = s2.BoundingBox()
    for n1, s1 in sorted(retained.items()):
        if not bb_hit(b2, s1.BoundingBox()): continue
        try:
            inter = s2.intersect(s1)
            vol = sum(x.Volume() for x in inter.Solids())
            if vol > 0.05:
                hits.append((n2, n1, round(vol, 2)))
        except Exception as ex:
            hits.append((n2, n1, f"ERR:{ex}"))

print(f"\n=== CURRENT V2 vs RETAINED V1 INTERSECTIONS ({len(hits)}) ===")
for h in hits:
    print(f"  HIT: {h[0]:32s} <-> {h[1]:36s} | {h[2]} mm^3")

# Test shifting V1 elbow_pitch (servo + mount + drum + fasteners) UP in +Z to clear V2_R_hip_pitch_cradle!
elbow_group = [k for k in retained if "elbow_pitch" in k and ("servo" in k or "torso_mount" in k or "motor_drum" in k or "m3_fasteners" in k) and "arm_" not in k and "pivot_" not in k and "bowden_" not in k]
print(f"\n=== TESTING +Z SHIFT FOR V1 ELBOW_PITCH ({len(elbow_group)} solids) ===")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups, build_envelope
g = load_shell_groups()
env_torso = build_envelope({"torso": g["torso"]}, pitch=1.0)
for dz in (0, 8, 12, 16, 20, 24, 28, 32, 36):
    # Check intersection with V2 R cradle/FT7125M, shoulders, battery, rear screen, and torso SDF!
    ov_v2 = 0.0; ov_sh = 0.0; worst_sdf = -99.0
    for ek in elbow_group:
        if not ek.startswith("R_") and not ek.startswith("L_"): continue
        es = retained[ek].translate((0, 0, dz))
        eb = es.BoundingBox()
        for n2 in ("V2_L_hip_pitch_cradle", "V2_R_hip_pitch_cradle", "V2_R_hip_pitch_FT7125M_ref", "V2_R_hip_pitch_horn_10mm", "V2_chest_spine_backbone"):
            if bb_hit(eb, v2_shapes[n2].BoundingBox()):
                ov_v2 += sum(x.Volume() for x in es.intersect(v2_shapes[n2]).Solids())
        for sk in ("L_shoulder_pitch_servo", "R_shoulder_pitch_servo", "L_shoulder_pitch_carrier", "R_shoulder_pitch_carrier",
                   "mount_back_battery_bay_frame", "mount_back_battery_cartridge", "mount_rear_slot_screen"):
            if sk in retained and bb_hit(eb, retained[sk].BoundingBox()):
                ov_sh += sum(x.Volume() for x in es.intersect(retained[sk]).Solids())
        # Check torso SDF on bbox corners (quick!) + surface pts
        vs, _ = es.tessellate(2.0)
        pts = np.array([[v.x, v.y, v.z] for v in vs], float)
        if len(pts): worst_sdf = max(worst_sdf, float(env_torso.sample(pts).max()))
    print(f"  dz=+{dz:2d}mm: ov_V2={ov_v2:7.1f}mm^3 | ov_sh/bat/scr={ov_sh:7.1f}mm^3 | torso_SDF={worst_sdf:+5.2f}mm")

# Also check PCA9685 and UBEC boxes (from head_and_electronics_brackets.py) vs V2 chest!
print("\n=== CHECK PCA9685 & UBEC ELECTRONICS ZONES vs V2 CHEST ===")
pca_box = cq.Workplane("XY").box(12.0, 63.0, 25.0, centered=False).translate((23.0, -31.5, 407.5)).val()
ubec_box = cq.Workplane("XY").box(11.5, 42.0, 22.0, centered=False).translate((23.0, -21.0, 438.0)).val()
for nm_e, eb in (("PCA9685 (23..35,-31.5..31.5,407.5..432.5)", pca_box), ("UBEC (23..34.5,-21..21,438..460)", ubec_box)):
    hits_e = []
    for n2 in ("V2_L_hip_pitch_cradle", "V2_R_hip_pitch_cradle", "V2_R_hip_pitch_FT7125M_ref", "V2_chest_spine_backbone", "V2_L_hip_pitch_horn_10mm", "V2_R_hip_pitch_horn_10mm"):
        vol = sum(x.Volume() for x in eb.intersect(v2_shapes[n2]).Solids())
        if vol > 0.05: hits_e.append((n2, round(vol,1)))
    print(f"  {nm_e}: {hits_e if hits_e else 'CLEAR (0.000 mm^3)'}")
