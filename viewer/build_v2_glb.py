"""Export standalone Q1 V2 No-Bowden 3D scene -> 06_Q1_V2_NoBowden_CAD/viewer/q1_v2_nobowden.glb
containing:
  - Exact 593.15 mm stock Q1 translucent shell (opacity 0.20)
  - ALL TRUE RETAINED V1 hardware (read-only from 02_CAD_And_Simulation/Q1_Editable_Hardware.step)
  - ALL 39 V2 No-Bowden solids (from Q1_V2_NoBowden_Hardware.step), color-coded by role
  - Exact CAD mm Z-up -> glTF m Y-up transform matching viewer_glb_exporter.py!"""
import json, sys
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
VIEW_DIR = D6 / "viewer"
VIEW_DIR.mkdir(parents=True, exist_ok=True)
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

def is_replaced_or_shell(nm):
    if nm.startswith(("torso_torso", "pelvis_pelvis", "thigh_", "shin_", "foot_L_foot", "foot_R_foot",
                      "hip_pitch_", "shoulder_pitch_", "upper_arm_", "forearm_", "head_", "ankle_")):
        return True
    if any(k in nm for k in ("L_thigh_monolith", "R_thigh_monolith", "L_shin_monolith", "R_shin_monolith",
                             "L_foot_monolith", "R_foot_monolith",
                             "mount_chest_lower_truss", "mount_chest_upper_truss",
                             "mount_pelvis_waist_monolith", "mount_waist_pelvis_m3_fasteners")):
        return True
    if any(s in nm for s in ("hip_pitch_", "knee_pitch_", "ankle_pitch_", "_hip_roll_")):
        return True
    if any(s in nm for s in ("brass_L_hip_pitch", "brass_R_hip_pitch", "brass_L_knee_pitch", "brass_R_knee_pitch",
                             "brass_L_ankle_pitch", "brass_R_ankle_pitch", "brass_L_hip_roll", "brass_R_hip_roll", "brass_base",
                             "cover_screw_L_knee", "cover_screw_R_knee", "cover_screw_L_ankle", "cover_screw_R_ankle",
                             "cover_screw_L_hip_pitch", "cover_screw_R_hip_pitch", "cover_screw_L_hip_roll", "cover_screw_R_hip_roll", "cover_screw_base")):
        return True
    return False

def v2_color_and_cat(nm):
    if "FT7125M_ref" in nm or "DEAO_ref" in nm or "hip_roll_servo_ref" in nm:
        return (0.14, 0.16, 0.19, 1.0), 0.35, 0.55, "v2_servo"
    if "steel_rod" in nm or "spoke_rod" in nm or "axle_5mm" in nm or "idler_5mm" in nm or "relay_shaft" in nm:
        return (0.86, 0.89, 0.92, 1.0), 0.90, 0.25, "v2_metal"
    if "623ZZ_ref" in nm or "625ZZ_" in nm:
        return (0.78, 0.82, 0.86, 1.0), 0.88, 0.22, "v2_metal"
    if "horn_10mm" in nm or "relay_arm_" in nm or "horn_disc" in nm:
        return (0.94, 0.70, 0.18, 1.0), 0.82, 0.28, "v2_horn"
    if "torque_tube" in nm or "crank_leaf" in nm or "pillow_block" in nm:
        return (0.36, 0.46, 0.56, 1.0), 0.25, 0.50, "v2_mech"
    if "hip_pitch_cradle" in nm or "chest_spine" in nm or "chest_front_brace" in nm or "pelvis_dual_625zz" in nm:
        return (0.18, 0.52, 0.86, 1.0), 0.12, 0.45, "v2_chest"
    if "hip_roll_pelvis_yoke" in nm:
        return (0.26, 0.48, 0.88, 1.0), 0.14, 0.42, "v2_chest"
    if "hip_roll_thigh_cradle" in nm:
        return (0.12, 0.68, 0.88, 1.0), 0.14, 0.42, "v2_thigh"
    if "knee_universal_carrier" in nm:
        return (0.08, 0.62, 0.88, 1.0), 0.12, 0.45, "v2_thigh"
    if "brass_M3_" in nm:
        return (0.94, 0.72, 0.16, 1.0), 0.90, 0.25, "v2_metal"
    if "foot_monolith" in nm:
        return (0.12, 0.72, 0.66, 1.0), 0.12, 0.42, "v2_shin"
    if "ankle_universal_carrier" in nm:
        return (0.09, 0.68, 0.54, 1.0), 0.12, 0.45, "v2_shin"
    return (0.30, 0.60, 0.78, 1.0), 0.15, 0.50, "v2_other"

def v1_color(nm):
    if "servo" in nm:
        return (0.28, 0.31, 0.35, 1.0), 0.15, 0.65
    if "bowden_sheath" in nm:
        return (0.88, 0.60, 0.18, 0.95), 0.0, 0.55
    if "drum" in nm or "brass" in nm:
        return (0.72, 0.62, 0.38, 1.0), 0.75, 0.35
    if "battery" in nm:
        return (0.26, 0.42, 0.36, 1.0), 0.1, 0.6
    if "screen" in nm or "electronics" in nm:
        return (0.24, 0.48, 0.36, 1.0), 0.2, 0.55
    if "m3_fasteners" in nm or "pin" in nm or "bearing" in nm:
        return (0.72, 0.75, 0.78, 1.0), 0.85, 0.3
    return (0.52, 0.57, 0.62, 1.0), 0.10, 0.60

def cq_to_tm(shape, tol=0.25):
    vs, ts = shape.tessellate(tol)
    if len(vs) == 0 or len(ts) == 0:
        return None
    v = np.array([[p.x, p.y, p.z] for p in vs], float)
    f = np.asarray(ts, int)
    return trimesh.Trimesh(v, f, process=False)

scene = trimesh.Scene()
meta = {"parts": {}}

print("1) Exporting exact 593.15 mm stock Q1 translucent shell...", flush=True)
groups = load_shell_groups()
n_shell = 0
for gnm, grp in sorted(groups.items()):
    for part in grp.parts:
        tm = trimesh.Trimesh(part.vertices, part.faces, process=False)
        is_dark = any(w in part.name for w in ("sole", "eye", "camera", "waist", "head_3", "torso_7"))
        col = (0.25, 0.31, 0.36, 0.22) if is_dark else (0.58, 0.78, 0.86, 0.18)
        tm.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=col, alphaMode="BLEND", metallicFactor=0.0, roughnessFactor=0.65, doubleSided=True
            )
        )
        scene.add_geometry(tm, node_name=f"SHELL__{part.name}", geom_name=f"SHELL__{part.name}")
        meta["parts"][f"SHELL__{part.name}"] = {"cat": "shell", "label": part.name}
        n_shell += 1

print("2) Loading retained V1 hardware from Q1_Editable_Hardware.step...", flush=True)
v1 = load_step(ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step")
n_v1 = 0
for nm, sh in sorted(v1.items()):
    if is_replaced_or_shell(nm): continue
    # Preview trims clearing V2 L/R FT7125M factory ear screws (applied cleanly post-approval to V2 STEP/plates!)
    if nm == "mount_chest_electronics_tray":
        sh = sh.cut(cq.Workplane("XY").box(6.0, 16.0, 13.0, centered=False).translate((20.0, -32.0, 398.5)).val()).clean()
    elif nm == "mount_back_battery_bay_frame":
        sh = sh.cut(cq.Workplane("XY").box(2.5, 48.0, 26.0, centered=False).translate((-30.0, -24.0, 366.0)).val()).clean()
    tm = cq_to_tm(sh, tol=0.55)
    if tm is None: continue
    col, met, rgh = v1_color(nm)
    tm.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=col, alphaMode="OPAQUE", metallicFactor=met, roughnessFactor=rgh, doubleSided=True
        )
    )
    scene.add_geometry(tm, node_name=f"V1__{nm}", geom_name=f"V1__{nm}")
    meta["parts"][f"V1__{nm}"] = {"cat": "v1_kept", "label": nm}
    n_v1 += 1

print("3) Loading V2 No-Bowden hardware from Q1_V2_NoBowden_Hardware.step...", flush=True)
v2 = load_step(D6 / "Q1_V2_NoBowden_Hardware.step")
pcheck = json.loads((D6 / "Q1_V2_NoBowden_Parts_Check.json").read_text())
plate_map = {
    "hip_pitch_cradle": "Plate 01 (4-Post Cage + Pelvis U-Bridge, 6h 22m)",
    "chest_spine": "Plate 01 (4-Post Cage + Pelvis U-Bridge, 6h 22m)",
    "chest_front_brace": "Plate 01 (4-Post Cage + Pelvis U-Bridge, 6h 22m)",
    "pelvis_dual_625zz": "Plate 01 (4-Post Cage + Pelvis U-Bridge, 6h 22m)",
    "L_knee_universal_carrier": "Plate 02 (Left Leg PETG, 3h 15m)",
    "L_ankle_universal_carrier": "Plate 02 (Left Leg PETG, 3h 15m)",
    "R_knee_universal_carrier": "Plate 03 (Right Leg PETG, 3h 16m)",
    "R_ankle_universal_carrier": "Plate 03 (Right Leg PETG, 3h 16m)",
    "horn_10mm": "Plate 04 (100% Solid PETG, 1h 29m)",
    "relay_arm_": "Plate 04 (100% Solid PETG, 1h 29m)",
    "torque_tube": "Plate 04 (100% Solid PETG, 1h 29m)",
    "crank_leaf": "Plate 04 (100% Solid PETG, 1h 29m)",
    "hip_roll_pelvis_yoke": "Plate 05 (HipRoll PETG, 4h 51m)",
    "hip_roll_thigh_cradle": "Plate 05 (HipRoll PETG, 4h 51m)",
    "hip_roll_horn_disc": "Plate 05 (HipRoll PETG, 4h 51m)",
    "foot_monolith": "Plate 06 (Center-Shaft V2 Feet PETG, 4h 32m)",
}
n_v2 = 0
for nm, sh in sorted(v2.items()):
    tm = cq_to_tm(sh, tol=0.18)
    if tm is None: continue
    col, met, rgh, cat = v2_color_and_cat(nm)
    tm.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=col, alphaMode="OPAQUE", metallicFactor=met, roughnessFactor=rgh, doubleSided=True
        )
    )
    scene.add_geometry(tm, node_name=f"V2__{nm}", geom_name=f"V2__{nm}")
    k_l = nm.replace("V2_R_", "V2_L_")
    pinfo = pcheck["parts"].get(k_l, {})
    plate = next((v for k, v in plate_map.items() if k in nm), "Hardware (purchased)")
    meta["parts"][f"V2__{nm}"] = {
        "cat": cat, "label": nm, "plate": plate,
        "sdf_mm": pinfo.get("worst_sdf_mm"), "owner": pinfo.get("owner"),
        "printable": pinfo.get("printable", False),
    }
    n_v2 += 1

# Exact mm Z-up -> glTF m Y-up!
scene.apply_transform(np.array([[0.001, 0, 0, 0], [0, 0, 0.001, 0], [0, -0.001, 0, 0], [0, 0, 0, 1]]))
out_glb = VIEW_DIR / "q1_v2_nobowden.glb"
raw = scene.export(file_type="glb")
out_glb.write_bytes(raw)
meta["counts"] = {"shell": n_shell, "v1_kept": n_v1, "v2_parts": n_v2}
(VIEW_DIR / "v2_scene_meta.json").write_text(json.dumps(meta, indent=2))
print(f"DONE! Saved {out_glb.name} ({len(raw)/1e6:.2f} MB) | shell={n_shell}, v1_kept={n_v1}, v2={n_v2}", flush=True)
