import json, subprocess, uuid, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
PLATES = D6 / "bambu_a1_plates"
OUT = Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch\bambu_v133_check\Plate18_Q1_Grey_Knees_Ankles_Forearms_PLA_12pcs")

pb = subprocess.run(["python", str(D6 / "build_v2_bambu_plates.py")], capture_output=True, text=True)
print(pb.stdout, flush=True)
if pb.returncode != 0: raise RuntimeError(pb.stderr)

# Slice Plate18
p18 = PLATES / "Plate18_Q1_Grey_Knees_Ankles_Forearms_PLA_12pcs.3mf"
for old in OUT.glob("*"):
    if old.is_file(): old.unlink()
sr = subprocess.run([r"C:\Program Files\Bambu Studio\bambu-studio.exe", "--slice", "0", "--outputdir", str(OUT), str(p18)],
                    capture_output=True, text=True, timeout=600)
d = json.loads((OUT / "result.json").read_text(encoding="utf-8"))
print("SLICE Plate18 rc=", sr.returncode, "err=", d.get("error_string", ""), flush=True)
if sr.returncode != 0:
    raise RuntimeError(json.dumps(d, indent=2))
s = d["sliced_plates"][0]
sec = int(round(float(s["total_predication"])))
fg = round(float(s["filaments"][0]["total_used_g"]), 2)
pt = f"{sec//3600}h {(sec%3600)//60:02d}m {sec%60:02d}s"
wm = str(s.get("warning_message", "") or "").replace("\n", " | ")
print(f"Plate18 OK: {fg}g {pt} warn={wm}", flush=True)

# Rebuild Master .3mf (v133 with clean Plate18 spacing!)
ps = sorted(PLATES.glob("Plate*.3mf"))
NS_C = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
NS_P = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
ET.register_namespace("", NS_C); ET.register_namespace("p", NS_P)
mr = ET.Element(f"{{{NS_C}}}model", unit="millimeter")
mr.set("{http://www.w3.org/XML/1998/namespace}lang", "en-US")
mr.set("requiredextensions", "p")
for k, v in [("Application", "BambuStudio-02.09.02.65"), ("BambuStudio:3mfVersion", "1"), ("Title", "Q1_V2_FullBody_21Plates_v133")]:
    ET.SubElement(mr, f"{{{NS_C}}}metadata", name=k).text = v
mres = ET.SubElement(mr, f"{{{NS_C}}}resources")
mbld = ET.SubElement(mr, f"{{{NS_C}}}build", **{f"{{{NS_P}}}UUID": str(uuid.uuid4())})
cfg = ET.Element("config")
with zipfile.ZipFile(ps[0]) as z0:
    bc = json.loads(z0.read("Metadata/project_settings.config").decode("utf-8"))
    bsi = z0.read("Metadata/slice_info.config")
    bfs = z0.read("Metadata/filament_sequence.json")
    bci = z0.read("Metadata/cut_information.xml")
mobjs = {}; mrels = []; no = 1; nr = 1
for pi, pf in enumerate(ps, 1):
    ox, oy = ((pi - 1) % 5) * 300.0, -((pi - 1) // 5) * 300.0
    with zipfile.ZipFile(pf) as zp:
        px = ET.fromstring(zp.read("3D/3dmodel.model"))
        mx = ET.fromstring(zp.read("Metadata/model_settings.config"))
        itr = {i.attrib["objectid"]: i.attrib["transform"] for i in px.findall(f".//{{{NS_C}}}build/{{{NS_C}}}item")}
        pel = ET.SubElement(cfg, "plate")
        ET.SubElement(pel, "metadata", key="plater_id", value=str(pi))
        ET.SubElement(pel, "metadata", key="plater_name", value=pf.stem)
        ET.SubElement(pel, "metadata", key="locked", value="false")
        for o in px.findall(f"./{{{NS_C}}}resources/{{{NS_C}}}object"):
            cp = o.find(f".//{{{NS_C}}}component")
            if cp is None: continue
            oid = o.attrib["id"]
            om = ET.fromstring(zp.read(cp.attrib[f"{{{NS_P}}}path"].lstrip("/")))
            npid = str(no); no += 1; noid = str(no); no += 1
            oi = om.find(f".//{{{NS_C}}}object"); oi.set("id", npid)
            pu = str(uuid.uuid4()); oi.set(f"{{{NS_P}}}UUID", pu)
            nrel = f"/3D/Objects/object_{nr}.model"
            mobjs[nrel.lstrip("/")] = ET.tostring(om, xml_declaration=True, encoding="utf-8")
            mrels.append((f"rel-{nr}", nrel)); nr += 1
            pn = pf.stem; fc = "0"
            for mo in mx.findall("./object"):
                if mo.attrib.get("id") == oid:
                    for md in mo.findall("./metadata"):
                        if md.attrib.get("key") == "name": pn = md.attrib["value"]
                        if "face_count" in md.attrib: fc = md.attrib["face_count"]
            ao = ET.SubElement(mres, f"{{{NS_C}}}object", id=noid, **{f"{{{NS_P}}}UUID": str(uuid.uuid4())}, type="model")
            cs_el = ET.SubElement(ao, f"{{{NS_C}}}components")
            ET.SubElement(cs_el, f"{{{NS_C}}}component", **{f"{{{NS_P}}}path": nrel}, objectid=npid,
                          **{f"{{{NS_P}}}UUID": str(uuid.uuid4())}, transform="1 0 0 0 1 0 0 0 1 0 0 0")
            t_arr = itr[oid].split()
            t_arr[9] = f"{float(t_arr[9]) + ox:.4f}"; t_arr[10] = f"{float(t_arr[10]) + oy:.4f}"
            ET.SubElement(mbld, f"{{{NS_C}}}item", objectid=noid, **{f"{{{NS_P}}}UUID": str(uuid.uuid4())},
                          transform=" ".join(t_arr), printable="1")
            mo = ET.SubElement(cfg, "object", id=noid)
            ET.SubElement(mo, "metadata", key="name", value=pn)
            ET.SubElement(mo, "metadata", key="extruder", value="1")
            ET.SubElement(mo, "metadata", face_count=fc)
            mp_el = ET.SubElement(mo, "part", id=npid, subtype="normal_part", uuid=pu)
            for ak, av in [("name",pn),("matrix","1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"),
                           ("source_file",pn),("source_object_id","0"),("source_volume_id","0"),
                           ("source_offset_x","0"),("source_offset_y","0"),("source_offset_z","0")]:
                ET.SubElement(mp_el, "metadata", key=ak, value=av)
            mi = ET.SubElement(pel, "model_instance")
            ET.SubElement(mi, "metadata", key="object_id", value=noid)
            ET.SubElement(mi, "metadata", key="instance_id", value="0")
            ET.SubElement(mi, "metadata", key="identify_id", value=str(no))
master = PLATES / "Q1_V2_All_21_Plates_Master_BambuA1.3mf"
ct = '''<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/><Default Extension="config" ContentType="text/xml"/><Default Extension="json" ContentType="application/json"/><Default Extension="xml" ContentType="application/xml"/></Types>'''
rr = '''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'''
mrx = '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(
    f'<Relationship Target="{t}" Id="{r}" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>' for r, t in mrels
) + '</Relationships>'
ET.indent(cfg, space="  ")
with zipfile.ZipFile(master, "w", compression=zipfile.ZIP_DEFLATED) as zm:
    zm.writestr("[Content_Types].xml", ct); zm.writestr("_rels/.rels", rr)
    zm.writestr("3D/3dmodel.model", ET.tostring(mr, xml_declaration=True, encoding="utf-8"))
    zm.writestr("3D/_rels/3dmodel.model.rels", mrx)
    for k, v in mobjs.items(): zm.writestr(k, v)
    zm.writestr("Metadata/project_settings.config", json.dumps(bc, indent=2))
    zm.writestr("Metadata/model_settings.config", ET.tostring(cfg, xml_declaration=True, encoding="utf-8"))
    zm.writestr("Metadata/slice_info.config", bsi)
    zm.writestr("Metadata/filament_sequence.json", bfs)
    zm.writestr("Metadata/cut_information.xml", bci)
print(f"MASTER v133 REBUILT: {master.stat().st_size/1e6:.2f} MB", flush=True)

# Update V2_SLICE_RESULTS.json
sp = PLATES / "V2_SLICE_RESULTS.json"
sd = json.loads(sp.read_text(encoding="utf-8"))
for pl in sd["plates"]:
    if pl["plate"] == p18.name:
        pl.update({"ok": True, "rc": 0, "error_string": "Success.", "filament_g": fg,
                   "print_time_seconds": sec, "print_time_str": pt, "warning_message": wm, "cached": False})
sd["total_petg_g"] = round(sum(x["filament_g"] for x in sd["plates"] if x["material"] == "PETG"), 2)
sd["total_pla_g"]  = round(sum(x["filament_g"] for x in sd["plates"] if x["material"] == "PLA"), 2)
sd["total_filament_g"] = round(sd["total_petg_g"] + sd["total_pla_g"], 2)
ts = sum(x["print_time_seconds"] for x in sd["plates"])
sd["total_print_time_seconds"] = ts
sd["total_print_time_str"] = f"{ts//3600}h {(ts%3600)//60:02d}m {ts%60:02d}s"
sd["warnings_count"] = sum(1 for x in sd["plates"] if x["warning_message"])
sd["all_ok"] = all(x["ok"] for x in sd["plates"])
sp.write_text(json.dumps(sd, indent=2), encoding="utf-8")
print(f"FINAL v133 SLICE: all_ok={sd['all_ok']} | PETG={sd['total_petg_g']}g + PLA={sd['total_pla_g']}g = {sd['total_filament_g']}g | {sd['total_print_time_str']} | warns={sd['warnings_count']}", flush=True)

# Refresh viewer manifest
bm = subprocess.run(["python", r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch\build_parts_manifest.py"], capture_output=True, text=True)
print(bm.stdout, flush=True)
if bm.returncode != 0: raise RuntimeError(bm.stderr)
