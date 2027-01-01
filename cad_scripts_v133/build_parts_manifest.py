"""Build 06_Q1_V2_NoBowden_CAD/viewer/parts_manifest.json + exact binary STL cache
straight from ALL 21 Bambu Lab A1 .3mf plates (0 modifications to any STL or .3mf!).
Includes real mesh diagnostics + known user screenshot notes so the Parts Verification Web App
displays the EXACT geometry Bambu Studio opens, down to every vertex, triangle, and bed XY offset."""
import json, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
import manifold3d as mf

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
PLATES_DIR = D6 / "bambu_a1_plates"
OUT_CACHE = D6 / "viewer" / "plate_parts"
OUT_CACHE.mkdir(parents=True, exist_ok=True)
for old in OUT_CACHE.glob("*.stl"):
    old.unlink()

SLICE = json.loads((PLATES_DIR / "V2_SLICE_RESULTS.json").read_text(encoding="utf-8"))
slice_by_name = {p["plate"]: p for p in SLICE["plates"]}
summary_list = json.loads((PLATES_DIR / "V2_PLATES_SUMMARY.json").read_text(encoding="utf-8")) if (PLATES_DIR / "V2_PLATES_SUMMARY.json").exists() else []
sum_by_name = {p["plate"]: p for p in summary_list}

# v132 post-fix verification notes (freshly re-verify all updated parts in the browser!)
USER_NOTES = {
    "V2_chest_spine_backbone.stl": ("fix", [], "v133 fixed: rebuilt from B-Rep STEP restoring FT7125M motor mounts & 4x screw pockets (0.000 mm3 hit) + flat solid waist pillars + rear battery bosses."),
    "V2_L_hip_roll_pelvis_yoke.stl": ("pending", [], "Answer: YES — that rear circular pocket holds the 625ZZ idler bearing supporting the tail of the hip_roll servo on a Ø5 mm stub axle (2.00 mm radial wall)."),
    "V2_R_hip_roll_pelvis_yoke.stl": ("pending", [], "Answer: YES — rear 625ZZ idler bearing ear (2.00 mm radial wall)."),
    "V2_L_upper_motor_unit.stl": ("fix", [], "v133 fixed: reinforced cracked outer elbow/shoulder screw ear flanges (+1.90 cc, 0 servo hit)."),
    "V2_R_upper_motor_unit.stl": ("fix", [], "v133 fixed: reinforced cracked outer elbow/shoulder screw ear flanges (+1.91 cc, 0 servo hit)."),
    "V2_L_foot_monolith.stl": ("fix", [], "v133 fixed: added 2x bottom M3x5x4 insert bores (sole X=6, 42) + 2x side insert pads (upper X=18, Z=8.6)."),
    "V2_R_foot_monolith.stl": ("fix", [], "v133 fixed: mirrored 4x new M3x5x4 insert bores for 3-pt sole & upper locks."),
    "head_white_single.stl": ("fix", [], "v133 fixed: unprotected local Taubin smooth on scarred cheeks (1-pc, visor/cam/OLED/speaker untouched)."),
    "torso_torso_0_back.stl": ("fix", [], "v133 fixed: TRUE inward thickening (37.55 -> 55.91 cc solid wall!) + shoulder hairline crack smoothed."),
    "torso_torso_0_front.stl": ("fix", [], "v133 fixed: TRUE inward thickening (35.15 -> 52.16 cc!) + LED-corner notch smoothed."),
    "upper_arm_L_upper_arm_back.stl": ("fix", [], "v133 fixed: TRUE inward thickening (5.34 -> 7.29 cc solid wall!)."),
    "upper_arm_R_upper_arm_back.stl": ("fix", [], "v133 fixed: TRUE inward thickening (5.33 -> 7.28 cc!) + inner lip crack smoothed."),
    "upper_arm_L_shoulder_roll_front.stl": ("fix", [], "v133 fixed: smoothed ragged notched mating rim."),
    "upper_arm_R_shoulder_roll_front.stl": ("fix", [], "v133 fixed: smoothed ragged notched mating rim."),
    "hip_pitch_L_white_front.stl": ("fix", [], "v133 fixed: clean thick 2.2 mm shell + solid stepped M3."),
    "hip_pitch_R_white_front.stl": ("fix", [], "v133 fixed: clean thick 2.2 mm shell + bottom notch smoothed."),
    "hip_pitch_L_white_back.stl": ("fix", [], "v133 fixed: thin cutout strips trimmed & smoothed."),
    "hip_pitch_R_white_back.stl": ("fix", [], "v133 fixed: 3 thin cutout strips trimmed & smoothed."),
    "thigh_L_white_back.stl": ("fix", [], "v133 fixed: horizontal rectangular upper slot filled smoothly solid."),
    "thigh_R_white_back.stl": ("fix", [], "v133 fixed: horizontal rectangular upper slot filled smoothly solid."),
    "shin_R_white_back_pt1.stl": ("fix", [], "v133 fixed: bottom hook ear trimmed flush."),
    "shin_R_white_back_pt2.stl": ("fix", [], "v133 fixed: torn horseshoe right tip smoothed."),
    "pelvis_grey_collar_front.stl": ("fix", [], "v133 fixed: inner corner spurs smoothed."),
    "shoulder_pitch_L_shoulder_front.stl": ("fix", [], "v133 fixed: 2 cheek slit punctures plugged cleanly with curved inner sphere."),
    "shoulder_pitch_R_shoulder_front.stl": ("fix", [], "v133 fixed: 2 cheek slit punctures plugged cleanly with curved inner sphere."),
    "shin_L_grey_knee_front.stl": ("fix", [], "v133 fixed: overhanging rim ribbons trimmed flush to solid 2.4 mm arch."),
    "shin_L_grey_knee_back.stl": ("fix", [], "v133 fixed: overhanging rim ribbons trimmed flush to solid 2.4 mm arch."),
    "shin_R_grey_knee_front.stl": ("fix", [], "v133 fixed: overhanging rim ribbons trimmed flush to solid 2.4 mm arch."),
    "shin_R_grey_knee_back.stl": ("fix", [], "v133 fixed: overhanging rim ribbons trimmed flush to solid 2.4 mm arch."),
    "forearm_L_grey_cuff_upper.stl": ("fix", [], "v133 fixed: full dome-arc spherical liner seals upper-rim black slit."),
    "forearm_R_grey_cuff_upper.stl": ("fix", [], "v133 fixed: full dome-arc spherical liner seals upper-rim black slit."),
    "forearm_L_grey_cuff_lower.stl": ("fix", [], "v133 fixed: full dome-arc slit seal + tail trimmed."),
    "forearm_R_grey_cuff_lower.stl": ("fix", [], "v133 fixed: full dome-arc slit seal + tail trimmed."),
    "foot_L_grey_sole_trim.stl": ("fix", [], "v133 fixed: 3-point REAL circular stepped M3 counterbores (rear M3_3 + mid X=6 + toe X=42)."),
    "foot_R_grey_sole_trim.stl": ("fix", [], "v133 fixed: 3-point REAL circular stepped M3 counterbores."),
    "foot_L_white_upper.stl": ("fix", [], "v133 fixed: 3-point REAL circular stepped M3 counterbores (heel M3_2 + L/R side X=18, Z=8.6)."),
    "foot_R_white_upper.stl": ("fix", [], "v133 fixed: 3-point REAL circular stepped M3 counterbores."),
    "torso_cosmetic_fixed_waist_trim.stl": ("fix", [], "v133 fixed: mathematically smooth extruded ring (zero seam crack)."),
    "torso_slate_waist_pt3.stl": ("fix", [], "v133 fixed: jagged fins replaced with crisp beveled block."),
}

NS_C = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
NS_P = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"

plates_out = []
total_parts = 0
for pf in sorted(PLATES_DIR.glob("Plate*.3mf")):
    # Extract plate number for clean sorting (Plate01..Plate21)
    pcode = pf.name.split("_")[0]  # Plate01..Plate21
    sl = slice_by_name.get(pf.name, {})
    sm = sum_by_name.get(pf.name, {})
    p_entry = {
        "code": pcode,
        "filename": pf.name,
        "title": pf.stem.replace("_", " "),
        "material": sl.get("material", sm.get("material", "PETG")),
        "infill": sm.get("infill", ""),
        "walls": sm.get("walls", ""),
        "filament_g": sl.get("filament_g", 0.0),
        "print_time": sl.get("print_time_str", ""),
        "warning": sl.get("warning_message", ""),
        "cached_slice": sl.get("cached", False),
        "parts": [],
    }
    with zipfile.ZipFile(pf) as z:
        px = ET.fromstring(z.read("3D/3dmodel.model"))
        mx = ET.fromstring(z.read("Metadata/model_settings.config"))
        itr = {i.attrib["objectid"]: i.attrib["transform"] for i in px.findall(f".//{{{NS_C}}}build/{{{NS_C}}}item")}
        name_map = {}
        for mo in mx.findall("./object"):
            oid = mo.attrib.get("id", "")
            for md in mo.findall("./metadata"):
                if md.attrib.get("key") == "name":
                    name_map[oid] = md.attrib["value"]
        idx = 0
        for o in px.findall(f"./{{{NS_C}}}resources/{{{NS_C}}}object"):
            cp = o.find(f".//{{{NS_C}}}component")
            if cp is None:
                continue
            idx += 1
            oid = o.attrib["id"]
            nm = name_map.get(oid, f"part_{idx}.stl")
            om = ET.fromstring(z.read(cp.attrib[f"{{{NS_P}}}path"].lstrip("/")))
            vs = np.array([[float(v.attrib["x"]), float(v.attrib["y"]), float(v.attrib["z"])]
                           for v in om.findall(f".//{{{NS_C}}}vertex")], dtype=np.float32)
            fs = np.array([[int(t.attrib["v1"]), int(t.attrib["v2"]), int(t.attrib["v3"])]
                           for t in om.findall(f".//{{{NS_C}}}triangle")], dtype=np.int64)
            pt = [float(x) for x in itr[oid].split()]
            bed_x, bed_y, bed_z = pt[9], pt[10], pt[11]

            # Save EXACT binary STL in cache (zero decimation / modification!)
            safe_stem = f"{pcode}_{idx:02d}_{Path(nm).stem}.stl"
            out_stl = OUT_CACHE / safe_stem
            tm_raw = trimesh.Trimesh(vertices=vs, faces=fs, process=False)
            tm_raw.export(str(out_stl))

            # Run quick mesh diagnostics
            tm = trimesh.Trimesh(vertices=vs, faces=fs, process=True)
            vol_mm3 = abs(float(tm.volume))
            area = float(tm.area)
            sv = area / max(vol_mm3, 1e-6)
            tiny_tris = int((tm.area_faces < 0.01).sum())
            mm = mf.Manifold(mf.Mesh(vert_properties=np.ascontiguousarray(tm.vertices, np.float32),
                                     tri_verts=np.ascontiguousarray(tm.faces, np.uint32)))
            comps = len(mm.decompose())
            ext = [round(float(x), 1) for x in tm.extents]

            # Auto-flag technical warnings
            auto_flags = []
            if not tm.is_watertight: auto_flags.append("Not watertight")
            if not tm.is_winding_consistent: auto_flags.append("Bad winding")
            if comps > 1: auto_flags.append(f"{comps} islands")
            if tiny_tris > 1500: auto_flags.append(f"{tiny_tris} tiny tris")
            if sv > 2.0: auto_flags.append(f"Thin (S/V {sv:.1f})")
            if p_entry["warning"] and Path(nm).stem in p_entry["warning"]:
                auto_flags.append("Overhang notice")

            default_status, default_tags, default_note = USER_NOTES.get(nm, ("pending", [], ""))
            if default_status == "pending" and any(k in auto_flags for k in ["Not watertight", "Bad winding"]):
                default_status = "fix"

            p_entry["parts"].append({
                "id": f"{pcode}_{idx:02d}",
                "name": nm,
                "plate": pcode,
                "stl_url": f"plate_parts/{safe_stem}",
                "bed_pos": [round(bed_x, 2), round(bed_y, 2), round(bed_z, 2)],
                "ext": ext,
                "tris": int(len(tm.faces)),
                "vol_cm3": round(vol_mm3 / 1000.0, 2),
                "sv_ratio": round(sv, 2),
                "tiny_tris": tiny_tris,
                "comps": comps,
                "watertight": bool(tm.is_watertight),
                "winding_ok": bool(tm.is_winding_consistent),
                "auto_flags": auto_flags,
                "default_status": default_status,
                "default_tags": default_tags,
                "default_note": default_note,
            })
            total_parts += 1
    plates_out.append(p_entry)
    print(f"  {pcode} ({len(p_entry['parts']):2d} pcs)  {pf.name}", flush=True)

# Natural sort Plate01..Plate21
plates_out.sort(key=lambda x: int(x["code"].replace("Plate", "")))

manifest = {
    "version": SLICE.get("version", "v131"),
    "total_plates": len(plates_out),
    "total_parts": total_parts,
    "total_petg_g": SLICE.get("total_petg_g", 0),
    "total_pla_g": SLICE.get("total_pla_g", 0),
    "total_filament_g": SLICE.get("total_filament_g", 0),
    "total_print_time": SLICE.get("total_print_time_str", ""),
    "plates": plates_out,
}
mp = D6 / "viewer" / "parts_manifest.json"
mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"\nDONE: {mp.name} ({total_parts} parts across {len(plates_out)} plates) + {OUT_CACHE.name}/ cache!")

# Bonus quick print of Plate12 extents so we confirm the arm/fist mismatch fact!
p12 = [p for p in plates_out if p["code"] == "Plate12"][0]
print("\n=== PLATE 12 EXACT PART CHECK ===")
for pt in p12["parts"]:
    print(f"  {pt['name']:32s} ext={pt['ext']} vol={pt['vol_cm3']}cm3 tris={pt['tris']}")
