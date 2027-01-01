"""Build ready-to-slice Bambu Lab A1 .3mf plates inside 06_Q1_V2_NoBowden_CAD/bambu_a1_plates/
covering ALL 48/48 active V2 mechanical STLs (PETG, Plates 01..08) AND ALL 66 canonical Q1 v124 shell STLs
(PLA/PETG separated by filament color so zero AMS needed, Plates 09..14)!

Clones verified Bambu Studio A1 settings from Q1 ROBOT LEG TEST PRINT/ (read-only),
auto-orients flat at Z=0, gives every part its own movable <object>, and asserts zero overlap
with safe gaps on the 256x256mm bed."""
import json, math, uuid, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
STL_DIR = D6 / "printable_stls"
SH_DIR = D6 / "printable_stls_shells"
V123_DIR = SH_DIR / "05_V123_HiddenFlangeM3_Exact_Q1"
V126_DIR = SH_DIR / "07_V126_Exact_Stock_Q1_Shells_2pc"
OUT_DIR = D6 / "bambu_a1_plates"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE = sorted((ROOT / "Q1 ROBOT LEG TEST PRINT").glob("Plate01*.3mf"))[0]
with zipfile.ZipFile(TEMPLATE) as z:
    base_cfg = json.loads(z.read("Metadata/project_settings.config").decode("utf-8"))
    base_slice_info = z.read("Metadata/slice_info.config")
    base_fil_seq = z.read("Metadata/filament_sequence.json")
    base_cut_info = z.read("Metadata/cut_information.xml")

def make_cfg(mat="PETG", infill_pct="60%", walls=5, pattern="gyroid", lh="0.16", brim="6"):
    cfg = dict(base_cfg)
    if mat == "PETG":
        cfg.update({
            "filament_type": ["PETG"], "filament_density": ["1.27"],
            "filament_settings_id": ["Generic PETG @BBL A1"],
            "nozzle_temperature": ["245"], "nozzle_temperature_initial_layer": ["245"],
            "nozzle_temperature_range_low": ["230"], "nozzle_temperature_range_high": ["260"],
            "textured_plate_temp": ["75"], "textured_plate_temp_initial_layer": ["75"],
            "hot_plate_temp": ["75"], "hot_plate_temp_initial_layer": ["75"],
            "cool_plate_temp": ["70"], "cool_plate_temp_initial_layer": ["70"],
            "fan_min_speed": ["20"], "fan_max_speed": ["40"], "overhang_fan_speed": ["60"],
            "additional_cooling_fan_speed": ["0"], "close_fan_the_first_x_layers": ["3"],
            "temperature_vitrification": ["70"],
        })
    else:
        cfg.update({
            "filament_type": ["PLA"], "filament_density": ["1.24"],
            "filament_settings_id": ["Generic PLA @BBL A1"],
            "nozzle_temperature": ["220"], "nozzle_temperature_initial_layer": ["220"],
            "nozzle_temperature_range_low": ["190"], "nozzle_temperature_range_high": ["240"],
            "textured_plate_temp": ["65"], "textured_plate_temp_initial_layer": ["65"],
            "hot_plate_temp": ["65"], "hot_plate_temp_initial_layer": ["65"],
            "cool_plate_temp": ["55"], "cool_plate_temp_initial_layer": ["55"],
            "fan_min_speed": ["60"], "fan_max_speed": ["100"], "overhang_fan_speed": ["100"],
            "close_fan_the_first_x_layers": ["1"],
            "temperature_vitrification": ["55"],
        })
    cfg.update({
        "layer_height": lh, "initial_layer_print_height": "0.2",
        "wall_loops": str(walls), "sparse_infill_density": infill_pct,
        "sparse_infill_pattern": pattern,
        "enable_support": "1", "support_type": "tree(auto)", "support_style": "tree_slim",
        "support_threshold_angle": "35", "support_top_z_distance": "0.24",
        "support_bottom_z_distance": "0.24", "support_interface_top_layers": "2",
        "support_interface_bottom_layers": "2", "support_interface_spacing": "0.7",
        "support_object_xy_distance": "0.6", "support_base_pattern_spacing": "3",
        "tree_support_wall_count": "1",
        "brim_type": "outer_only", "brim_width": brim, "brim_object_gap": "0.1",
        "timelapse_type": "0",
    })
    return cfg

def orient_flat_z0(mesh: trimesh.Trimesh, keep_current=False) -> trimesh.Trimesh:
    tm = mesh.copy()
    if keep_current:
        c = 0.5 * (tm.bounds[0] + tm.bounds[1])
        tm.apply_translation([-c[0], -c[1], -tm.bounds[0, 2]])
        return tm
    best = None
    for R in [
        np.eye(3),
        trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0])[:3, :3],
        trimesh.transformations.rotation_matrix(math.pi/2, [1, 0, 0])[:3, :3],
        trimesh.transformations.rotation_matrix(-math.pi/2, [1, 0, 0])[:3, :3],
        trimesh.transformations.rotation_matrix(math.pi/2, [0, 1, 0])[:3, :3],
        trimesh.transformations.rotation_matrix(-math.pi/2, [0, 1, 0])[:3, :3],
    ]:
        t = tm.copy(); t.apply_transform(np.vstack([np.column_stack([R, [0, 0, 0]]), [0, 0, 0, 1]]))
        zmin, zmax = float(t.bounds[0, 2]), float(t.bounds[1, 2])
        bot_faces = t.triangles_center[:, 2] < (zmin + 0.35)
        score = float(t.area_faces[bot_faces].sum()) - (zmax - zmin) * 8.0
        if best is None or score > best[0]:
            best = (score, t)
    out = best[1]
    c = 0.5 * (out.bounds[0] + out.bounds[1])
    out.apply_translation([-c[0], -c[1], -out.bounds[0, 2]])
    return out

def pack_shelf(items_with_mesh, bed=256.0, margin=8.0, gap=10.0):
    def rot_z(tm, deg):
        t = tm.copy()
        if deg:
            t.apply_transform(trimesh.transformations.rotation_matrix(math.radians(deg), [0, 0, 1]))
            c = 0.5 * (t.bounds[0] + t.bounds[1])
            t.apply_translation([-c[0], -c[1], -t.bounds[0, 2]])
        return t
    def try_pack(its, fixed=False):
        ordered = sorted(its, key=lambda x: -max(float(x[1].extents[0]), float(x[1].extents[1])))
        x, y, row_h = margin, margin, 0.0
        placed = []
        for nm, tm in ordered:
            cands = [(tm, float(tm.extents[0]), float(tm.extents[1]))]
            if not fixed:
                t90 = rot_z(tm, 90)
                cands.append((t90, float(t90.extents[0]), float(t90.extents[1])))
            chosen = None
            for ct, sx, sy in cands:
                if x + sx <= bed - margin and y + sy <= bed - margin:
                    if chosen is None or sy < chosen[2]: chosen = (ct, sx, sy)
            if chosen is None and x > margin:
                x = margin; y += row_h + gap; row_h = 0.0
                for ct, sx, sy in cands:
                    if x + sx <= bed - margin and y + sy <= bed - margin:
                        if chosen is None or sy < chosen[2]: chosen = (ct, sx, sy)
            if chosen is None: return None
            ct, sx, sy = chosen
            placed.append((nm, ct, x + sx/2.0, y + sy/2.0))
            x += sx + gap
            row_h = max(row_h, sy)
        return placed
    strategies = [
        ([(nm, rot_z(tm, 90) if tm.extents[0] > tm.extents[1] else tm) for nm, tm in items_with_mesh], True),
        ([(nm, rot_z(tm, 90) if tm.extents[1] > tm.extents[0] else tm) for nm, tm in items_with_mesh], True),
        (items_with_mesh, False),
        ([(nm, rot_z(tm, 90)) for nm, tm in items_with_mesh], False),
    ]
    placed = None
    for st, fx in strategies:
        p = try_pack(st, fixed=fx)
        if p is not None:
            placed = p; break
    if placed is None:
        # Retry with compact 7mm gap (still >5mm outer brim!)
        if gap > 7.0:
            return pack_shelf(items_with_mesh, bed=bed, margin=7.0, gap=7.0)
        raise RuntimeError(f"Plate overflow packing {len(items_with_mesh)} pcs: " + ", ".join(f"{n}({t.extents[0]:.0f}x{t.extents[1]:.0f})" for n, t in items_with_mesh))
    bx0 = min(cx - tm.extents[0]/2 for _, tm, cx, cy in placed)
    bx1 = max(cx + tm.extents[0]/2 for _, tm, cx, cy in placed)
    by0 = min(cy - tm.extents[1]/2 for _, tm, cx, cy in placed)
    by1 = max(cy + tm.extents[1]/2 for _, tm, cx, cy in placed)
    dx = 128.0 - (bx0 + bx1)/2.0; dy = 128.0 - (by0 + by1)/2.0
    final = [(nm, tm, cx + dx, cy + dy) for nm, tm, cx, cy in placed]
    min_gap = 999.0
    for i in range(len(final)):
        ni, ti, xi, yi = final[i]
        ax0, ax1 = xi - ti.extents[0]/2, xi + ti.extents[0]/2
        ay0, ay1 = yi - ti.extents[1]/2, yi + ti.extents[1]/2
        assert ax0 >= 6 and ax1 <= 250 and ay0 >= 6 and ay1 <= 250, f"{ni} outside safe bed: [{ax0:.1f},{ax1:.1f}]x[{ay0:.1f},{ay1:.1f}]"
        for j in range(i+1, len(final)):
            nj, tj, xj, yj = final[j]
            bx0, bx1 = xj - tj.extents[0]/2, xj + tj.extents[0]/2
            by0, by1 = yj - tj.extents[1]/2, yj + tj.extents[1]/2
            sep = max(max(bx0 - ax1, ax0 - bx1), max(by0 - ay1, ay0 - by1))
            min_gap = min(min_gap, sep)
            assert sep >= gap - 0.2, f"Tight gap {sep:.2f}mm between {ni} and {nj}!"
    return final, round(min_gap, 2)

def write_bambu_3mf(out_path: Path, placed, cfg: dict):
    NS_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    NS_PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
    ET.register_namespace("", NS_CORE); ET.register_namespace("p", NS_PROD)
    root_model = ET.Element(f"{{{NS_CORE}}}model", unit="millimeter")
    root_model.set("{http://www.w3.org/XML/1998/namespace}lang", "en-US")
    root_model.set("requiredextensions", "p")
    for k, v in [("Application", "BambuStudio-02.09.02.65"), ("BambuStudio:3mfVersion", "1"), ("Title", out_path.stem)]:
        m = ET.SubElement(root_model, f"{{{NS_CORE}}}metadata", name=k); m.text = v
    resources = ET.SubElement(root_model, f"{{{NS_CORE}}}resources")
    build = ET.SubElement(root_model, f"{{{NS_CORE}}}build", **{f"{{{NS_PROD}}}UUID": str(uuid.uuid4())})
    cfg_root = ET.Element("config"); plate_el = ET.SubElement(cfg_root, "plate")
    for pk, pv in [("plater_id", "1"), ("plater_name", out_path.stem), ("locked", "false")]:
        ET.SubElement(plate_el, "metadata", key=pk, value=pv)
    obj_files = {}; rels = []
    for idx, (nm, tm, cx, cy) in enumerate(placed, start=1):
        obj_id, part_id = str(idx * 2), str(idx * 2 - 1)
        part_uuid, obj_uuid = str(uuid.uuid4()), str(uuid.uuid4())
        om = ET.Element(f"{{{NS_CORE}}}model", unit="millimeter")
        om.set("{http://www.w3.org/XML/1998/namespace}lang", "en-US")
        ores = ET.SubElement(om, f"{{{NS_CORE}}}resources")
        oobj = ET.SubElement(ores, f"{{{NS_CORE}}}object", id=part_id, **{f"{{{NS_PROD}}}UUID": part_uuid}, type="model")
        omesh = ET.SubElement(oobj, f"{{{NS_CORE}}}mesh")
        verts_el = ET.SubElement(omesh, f"{{{NS_CORE}}}vertices")
        for v in tm.vertices:
            ET.SubElement(verts_el, f"{{{NS_CORE}}}vertex", x=f"{v[0]:.6f}", y=f"{v[1]:.6f}", z=f"{v[2]:.6f}")
        tris_el = ET.SubElement(omesh, f"{{{NS_CORE}}}triangles")
        for f in tm.faces:
            ET.SubElement(tris_el, f"{{{NS_CORE}}}triangle", v1=str(int(f[0])), v2=str(int(f[1])), v3=str(int(f[2])))
        rel_path = f"/3D/Objects/object_{idx}.model"
        obj_files[f"3D/Objects/object_{idx}.model"] = ET.tostring(om, xml_declaration=True, encoding="utf-8")
        rels.append((f"rel-{idx}", rel_path))
        aobj = ET.SubElement(resources, f"{{{NS_CORE}}}object", id=obj_id, **{f"{{{NS_PROD}}}UUID": obj_uuid}, type="model")
        comps = ET.SubElement(aobj, f"{{{NS_CORE}}}components")
        ET.SubElement(comps, f"{{{NS_CORE}}}component", **{f"{{{NS_PROD}}}path": rel_path}, objectid=part_id,
                      **{f"{{{NS_PROD}}}UUID": str(uuid.uuid4())}, transform="1 0 0 0 1 0 0 0 1 0 0 0")
        ET.SubElement(build, f"{{{NS_CORE}}}item", objectid=obj_id, **{f"{{{NS_PROD}}}UUID": str(uuid.uuid4())},
                      transform=f"1 0 0 0 1 0 0 0 1 {cx:.4f} {cy:.4f} 0", printable="1")
        mo = ET.SubElement(cfg_root, "object", id=obj_id)
        ET.SubElement(mo, "metadata", key="name", value=nm)
        ET.SubElement(mo, "metadata", key="extruder", value="1")
        ET.SubElement(mo, "metadata", face_count=str(len(tm.faces)))
        mp = ET.SubElement(mo, "part", id=part_id, subtype="normal_part", uuid=part_uuid)
        ET.SubElement(mp, "metadata", key="name", value=nm)
        ET.SubElement(mp, "metadata", key="matrix", value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1")
        ET.SubElement(mp, "metadata", key="source_file", value=nm)
        ET.SubElement(mp, "metadata", key="source_object_id", value="0")
        ET.SubElement(mp, "metadata", key="source_volume_id", value="0")
        ET.SubElement(mp, "metadata", key="source_offset_x", value="0")
        ET.SubElement(mp, "metadata", key="source_offset_y", value="0")
        ET.SubElement(mp, "metadata", key="source_offset_z", value="0")
        ET.SubElement(mp, "mesh_stat", face_count=str(len(tm.faces)), edges_fixed="0", degenerate_facets="0", facets_removed="0", facets_reversed="0", backwards_edges="0")
        mi = ET.SubElement(plate_el, "model_instance")
        ET.SubElement(mi, "metadata", key="object_id", value=obj_id)
        ET.SubElement(mi, "metadata", key="instance_id", value="0")
        ET.SubElement(mi, "metadata", key="identify_id", value=str(idx))
    ct = '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="config" ContentType="text/xml"/>
 <Default Extension="json" ContentType="application/json"/>
 <Default Extension="xml" ContentType="application/xml"/>
</Types>'''
    root_rels = '''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>'''
    m_rels = ['<?xml version="1.0" encoding="UTF-8"?>',
              '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for rid, tgt in rels:
        m_rels.append(f' <Relationship Target="{tgt}" Id="{rid}" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>')
    m_rels.append('</Relationships>')
    ET.indent(cfg_root, space="  ")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("3D/3dmodel.model", ET.tostring(root_model, xml_declaration=True, encoding="utf-8"))
        z.writestr("3D/_rels/3dmodel.model.rels", "\n".join(m_rels))
        for k, v in obj_files.items(): z.writestr(k, v)
        z.writestr("Metadata/project_settings.config", json.dumps(cfg, indent=2))
        z.writestr("Metadata/model_settings.config", ET.tostring(cfg_root, xml_declaration=True, encoding="utf-8"))
        z.writestr("Metadata/slice_info.config", base_slice_info)
        z.writestr("Metadata/filament_sequence.json", base_fil_seq)
        z.writestr("Metadata/cut_information.xml", base_cut_info)

# === PLATES 01..08: ALL 48/48 V2 MECHANICAL STLs (PETG) ===
# === PLATES 09..14: ALL 66 CANONICAL Q1 SHELL STLs (PLA, grouped by color!) ===
def mp(p): return (p, True) # keep_current=True for bed-preoriented shells where appropriate

PLATES = [
    ("Plate01_V2_Chest_Pelvis_Cage_PETG_4pcs.3mf",
     [(STL_DIR / n, False) for n in ["V2_chest_spine_backbone.stl", "V2_chest_front_brace.stl", "V2_chest_electronics_tray.stl", "V2_pelvis_dual_625zz_cradle.stl"]],
     make_cfg("PETG", "60%", 5, "gyroid", "0.16", "6"), 14.0),
    ("Plate02_V2_Left_Leg_Carriers_PETG_2pcs.3mf",
     [(STL_DIR / n, False) for n in ["V2_L_knee_universal_carrier.stl", "V2_L_ankle_universal_carrier.stl"]],
     make_cfg("PETG", "60%", 5, "gyroid", "0.16", "6"), 16.0),
    ("Plate03_V2_Right_Leg_Carriers_PETG_2pcs.3mf",
     [(STL_DIR / n, False) for n in ["V2_R_knee_universal_carrier.stl", "V2_R_ankle_universal_carrier.stl"]],
     make_cfg("PETG", "60%", 5, "gyroid", "0.16", "6"), 16.0),
    ("Plate04_V2_Horns_Cranks_Tubes_PETG_26pcs.3mf",
     [(STL_DIR / n, False) for n in [
         "V2_L_hip_pitch_horn_10mm.stl", "V2_R_hip_pitch_horn_10mm.stl",
         "V2_L_hip_pitch_torque_tube.stl", "V2_R_hip_pitch_torque_tube.stl",
         "V2_L_hip_pitch_spacer_sleeve.stl", "V2_R_hip_pitch_spacer_sleeve.stl",
         "V2_L_hip_pitch_output_flange.stl", "V2_R_hip_pitch_output_flange.stl",
         "V2_L_knee_horn_10mm.stl", "V2_R_knee_horn_10mm.stl",
         "V2_L_knee_crank_leaf.stl", "V2_R_knee_crank_leaf.stl",
         "V2_L_knee_tongue_hub.stl", "V2_R_knee_tongue_hub.stl",
         "V2_L_ankle_horn_10mm.stl", "V2_R_ankle_horn_10mm.stl",
         "V2_L_ankle_relay_arm_out.stl", "V2_R_ankle_relay_arm_out.stl",
         "V2_L_ankle_relay_arm_in.stl", "V2_R_ankle_relay_arm_in.stl",
         "V2_L_ankle_crank_leaf.stl", "V2_R_ankle_crank_leaf.stl",
         "V2_L_ankle_spacer_washer.stl", "V2_R_ankle_spacer_washer.stl",
         "V2_L_shoulder_pitch_hub.stl", "V2_R_shoulder_pitch_hub.stl",
     ]],
     make_cfg("PETG", "100%", 6, "zig-zag", "0.16", "6"), 12.0),
    ("Plate05_V2_HipRoll_Gimbals_PETG_6pcs.3mf",
     [(STL_DIR / n, False) for n in [
         "V2_L_hip_roll_pelvis_yoke.stl", "V2_R_hip_roll_pelvis_yoke.stl",
         "V2_L_hip_roll_thigh_cradle.stl", "V2_R_hip_roll_thigh_cradle.stl",
         "V2_L_hip_roll_horn_disc.stl", "V2_R_hip_roll_horn_disc.stl",
     ]],
     make_cfg("PETG", "60%", 5, "gyroid", "0.16", "6"), 14.0),
    ("Plate06_V2_Clean_Feet_PETG_2pcs.3mf",
     [(STL_DIR / n, False) for n in ["V2_L_foot_monolith.stl", "V2_R_foot_monolith.stl"]],
     make_cfg("PETG", "60%", 5, "gyroid", "0.16", "6"), 16.0),
    ("Plate07_V2_UpperBody_Motors_Neck_Forearms_PETG_10pcs.3mf",
     [(STL_DIR / n, False) for n in [
         "V2_L_upper_motor_unit.stl", "V2_R_upper_motor_unit.stl",
         "V2_neck_post_core.stl", "V2_head_esp_rail_bracket.stl",
         "V2_L_forearm_spar_beam.stl", "V2_R_forearm_spar_beam.stl",
         "V2_L_forearm_shell_bracket_fwd.stl", "V2_R_forearm_shell_bracket_fwd.stl",
         "V2_L_forearm_shell_bracket_rear.stl", "V2_R_forearm_shell_bracket_rear.stl",
     ]],
     make_cfg("PETG", "60%", 5, "gyroid", "0.16", "6"), 12.0),
    ("Plate08_V2_Battery_Cartridge_Trim_PETG_4pcs.3mf",
     [(STL_DIR / n, False) for n in [
         "V2_back_battery_bay_frame.stl", "V2_back_battery_cartridge.stl",
         "V2_back_dc_jack_bezel.stl", "V2_back_led_diffuser.stl",
     ]],
     make_cfg("PETG", "40%", 4, "gyroid", "0.16", "5"), 12.0),
    # --- SHELL PLATES (Exact Q1 Colors · Zero AMS · v126 Exact Stock Q1 + Sculpted Fists!) ---
    ("Plate09_Q1_White_Head_Trim_PLA_2pcs.3mf",
     [(SH_DIR / "01_White_Shells_2pc/head_white_single.stl", False),
      (V126_DIR / "torso_torso_2_trim.stl", False)],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 14.0),
    ("Plate10_Q1_White_TorsoBack_Trim_PLA_2pcs.3mf",
     [(V123_DIR / "torso_torso_0_back.stl", False),
      (V126_DIR / "torso_torso_1_trim.stl", False)],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 10.0),
    ("Plate11_Q1_White_UpperArms_PLA_8pcs.3mf",
     [(V123_DIR / n, False) for n in [
         "upper_arm_L_shoulder_roll_front.stl", "upper_arm_L_shoulder_roll_back.stl",
         "upper_arm_R_shoulder_roll_front.stl", "upper_arm_R_shoulder_roll_back.stl",
         "upper_arm_L_upper_arm_front.stl", "upper_arm_L_upper_arm_back.stl",
         "upper_arm_R_upper_arm_front.stl", "upper_arm_R_upper_arm_back.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 9.0),
    ("Plate12_Q1_White_Forearms_Fists_PLA_4pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "forearm_L_white_upper.stl", "forearm_L_white_lower.stl",
         "forearm_R_white_upper.stl", "forearm_R_white_lower.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 14.0),
    ("Plate20_Q1_White_Feet_Uppers_PLA_2pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "foot_L_white_upper.stl", "foot_R_white_upper.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 16.0),
    ("Plate21_Q1_White_TorsoFront_PLA_1pc.3mf",
     [(V123_DIR / "torso_torso_0_front.stl", False)],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 14.0),
    ("Plate13_Q1_White_Pelvis_HipPitch_PLA_6pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "pelvis_white_front.stl", "pelvis_white_back.stl",
         "hip_pitch_L_white_front.stl", "hip_pitch_L_white_back.stl",
         "hip_pitch_R_white_front.stl", "hip_pitch_R_white_back.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 9.0),
    ("Plate14_Q1_White_HipRoll_Shells_PLA_4pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "thigh_L_hip_roll_front.stl", "thigh_L_hip_roll_back.stl",
         "thigh_R_hip_roll_front.stl", "thigh_R_hip_roll_back.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 12.0),
    ("Plate15_Q1_White_Thighs_Shins_L_PLA_4pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "thigh_L_white_front.stl", "thigh_L_white_back.stl",
         "shin_L_white_front.stl", "shin_L_white_back.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 9.0),
    ("Plate16_Q1_White_Thighs_Shins_R_PLA_4pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "thigh_R_white_front.stl", "thigh_R_white_back.stl",
         "shin_R_white_front.stl", "shin_R_white_back.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "5"), 9.0),
    ("Plate17_Q1_Grey_Shoulders_Pelvis_Hips_PLA_8pcs.3mf",
     [(V123_DIR / n, False) for n in [
         "shoulder_pitch_L_shoulder_front.stl", "shoulder_pitch_L_shoulder_back.stl",
         "shoulder_pitch_R_shoulder_front.stl", "shoulder_pitch_R_shoulder_back.stl",
     ]] + [(V126_DIR / n, False) for n in [
         "pelvis_grey_collar_front.stl", "pelvis_grey_collar_back.stl",
         "hip_pitch_L_grey_cap.stl", "hip_pitch_R_grey_cap.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "4"), 9.0),
    ("Plate18_Q1_Grey_Knees_Ankles_Forearms_PLA_12pcs.3mf",
     [(V126_DIR / n, False) for n in [
         "shin_L_grey_knee_front.stl", "shin_L_grey_knee_back.stl",
         "shin_R_grey_knee_front.stl", "shin_R_grey_knee_back.stl",
         "ankle_L_grey_cuff_front.stl", "ankle_L_grey_cuff_back.stl",
         "ankle_R_grey_cuff_front.stl", "ankle_R_grey_cuff_back.stl",
         "forearm_L_grey_cuff_upper.stl", "forearm_L_grey_cuff_lower.stl",
         "forearm_R_grey_cuff_upper.stl", "forearm_R_grey_cuff_lower.stl",
     ]],
     make_cfg("PLA", "15%", 3, "gyroid", "0.16", "4"), 12.0),
    ("Plate19_Q1_Trim_Waist_Soles_Visor_LED_PLA_6pcs.3mf",
     [(SH_DIR / "02_Grey_Charcoal_Shells_2pc/head_visor_front.stl", False)] +
     [(V126_DIR / n, False) for n in [
         "foot_L_grey_sole_trim.stl", "foot_R_grey_sole_trim.stl",
         "torso_slate_waist.stl",
         "torso_cosmetic_fixed_waist_trim.stl",
         "torso_blue_chest_indicator.stl",
     ]],
     make_cfg("PLA", "20%", 3, "gyroid", "0.16", "5"), 10.0),
]

# Verify 100% coverage of all active V2 mechanical STLs!
mech_used = {p.name for _, fl, _, _ in PLATES[:8] for p, _ in fl}
mech_disk = {p.name for p in STL_DIR.glob("*.stl")}
assert mech_used == mech_disk, f"Mech STL mismatch! missing={mech_disk-mech_used} extra={mech_used-mech_disk}"
total_stls = sum(len(fl) for _, fl, _, _ in PLATES)
print(f"Verified {len(mech_disk)}/{len(mech_disk)} V2 mech STLs + {total_stls-len(mech_disk)} canonical Q1 shell STLs = {total_stls} total STLs across {len(PLATES)} plates!")

def expand_floating_islands(p: Path, keep_current: bool):
    """If an STL holds multiple disconnected solids where any secondary island sits >1 mm off Z=0,
    split each solid into its own bed-flat Z=0 object so ZERO parts float mid-air on tree supports!"""
    import manifold3d as m3d
    tm = trimesh.load_mesh(p)
    me = m3d.Mesh(vert_properties=np.ascontiguousarray(tm.vertices, np.float32),
                  tri_verts=np.ascontiguousarray(tm.faces, np.uint32))
    me.merge()
    mf = m3d.Manifold(me)
    comps = [c for c in sorted(mf.decompose(), key=lambda c: -abs(c.volume())) if abs(c.volume()) >= 50.0]
    if not comps:
        comps = sorted(mf.decompose(), key=lambda c: -abs(c.volume()))[:1]
    if len(comps) <= 1:
        om = comps[0].to_mesh()
        cm = trimesh.Trimesh(vertices=np.array(om.vert_properties[:, :3], float),
                             faces=np.array(om.tri_verts, int), process=False)
        return [(p.name, orient_flat_z0(cm, keep_current=keep_current))]
    # Check whether any real component sits cleanly floating off the shared bed min Z
    zmins = [float(np.array(c.bounding_box()).reshape(2, 3)[0, 2]) for c in comps]
    z0_all = min(zmins)
    if max(z - z0_all for z in zmins) <= 1.0:
        u = comps[0]
        for c in comps[1:]: u = u + c
        om = u.to_mesh()
        cm = trimesh.Trimesh(vertices=np.array(om.vert_properties[:, :3], float),
                             faces=np.array(om.tri_verts, int), process=False)
        return [(p.name, orient_flat_z0(cm, keep_current=keep_current))]
    out = []
    for idx, c in enumerate(comps, start=1):
        om = c.to_mesh()
        cm = trimesh.Trimesh(vertices=np.array(om.vert_properties[:, :3], float),
                             faces=np.array(om.tri_verts, int), process=False)
        out.append((f"{p.stem}_pt{idx}.stl", orient_flat_z0(cm, keep_current=keep_current)))
    return out

import sys
KEEP_EXISTING = ("--keep-existing" in sys.argv)
if not KEEP_EXISTING:
    for old in OUT_DIR.glob("*.3mf"):
        old.unlink()

summary = []
for fname, fl, cfg, gap in PLATES:
    out = OUT_DIR / fname
    items = []
    for p, kc in fl:
        items.extend(expand_floating_islands(p, kc))
    if KEEP_EXISTING and out.exists():
        vol_cm3 = sum(abs(float(tm.volume)) for _, tm in items) / 1000.0
        inf = cfg["sparse_infill_density"]; mat = cfg["filament_type"][0]; walls = int(cfg["wall_loops"])
        rate = 0.048 if inf == "60%" else (0.068 if inf == "100%" else (0.040 if inf == "40%" else 0.032))
        est_h = round(vol_cm3 * rate + 0.25, 1)
        summary.append({"plate": fname, "material": mat, "parts": len(items), "infill": inf, "walls": walls,
                        "min_gap_mm": gap, "vol_cm3": round(vol_cm3, 1), "est_hours_approx": est_h,
                        "size_kb": round(out.stat().st_size / 1e3, 1)})
        print(f"  {fname:56s} | KEPT ({len(items):2d} pcs, {round(out.stat().st_size/1e3,1)} KB)")
        continue
    placed, min_gap = pack_shelf(items, bed=256.0, margin=8.0, gap=gap)
    write_bambu_3mf(out, placed, cfg)
    vol_cm3 = sum(abs(float(tm.volume)) for _, tm in items) / 1000.0
    inf = cfg["sparse_infill_density"]; mat = cfg["filament_type"][0]; walls = int(cfg["wall_loops"])
    rate = 0.048 if inf == "60%" else (0.068 if inf == "100%" else (0.040 if inf == "40%" else 0.032))
    est_h = round(vol_cm3 * rate + 0.25, 1)
    summary.append({"plate": fname, "material": mat, "parts": len(items), "infill": inf, "walls": walls,
                    "min_gap_mm": min_gap, "vol_cm3": round(vol_cm3, 1), "est_hours_approx": est_h,
                    "size_kb": round(out.stat().st_size / 1e3, 1)})
    print(f"  {fname:56s} | {len(items):2d} pcs | {mat:4s} {inf:>4s}/{walls}w | vol={vol_cm3:5.1f}cm3 | gap={min_gap:4.1f}mm | est~{est_h:.1f}h")

(OUT_DIR / "V2_PLATES_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\nALL {len(PLATES)} Bambu Lab A1 .3mf plates built ({total_stls} STLs) -> {OUT_DIR.name}/")
