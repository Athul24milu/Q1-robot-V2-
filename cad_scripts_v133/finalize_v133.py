"""Finalize v133:
1. Final gentle cheek smooth on head_white_single.stl (extend X<25.5, clear of visor X>=27.1).
2. Clean residual nm/0.0cc specks on ALL modified v133 STLs so Bambu CLI slices 100% rc=0!
3. Rebuild all 21 Bambu A1 .3mf plates + Q1_V2_All_21_Plates_Master_BambuA1.3mf (v133).
4. Slice-verify ALL modified v133 plates in Bambu Studio CLI (parallel 4x).
5. Update V2_SLICE_RESULTS.json, Q1_V2_NoBowden_Parts_Check.json (fabrication_ready=false),
   and refresh viewer/parts_manifest.json + plate_parts/ cache (v133)."""
import json, subprocess, time, uuid, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import trimesh
import manifold3d as m3d

t0 = time.time()
ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
SH = D6 / "printable_stls_shells"
V123 = SH / "05_V123_HiddenFlangeM3_Exact_Q1"
HEAD_STL = SH / "01_White_Shells_2pc" / "head_white_single.stl"
PLATES = D6 / "bambu_a1_plates"
BAMBU = r"C:\Program Files\Bambu Studio\bambu-studio.exe"
OUT_CHK = Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch\bambu_v133_check")
OUT_CHK.mkdir(parents=True, exist_ok=True)

# 1) Final tiny cheek polish on head_white_single.stl (X<25.5, clear of visor X>=27.1 & speaker holes!)
print("=== 1) HEAD CHEEK FINAL SMOOTH (X<25.5) ===", flush=True)
hd = trimesh.load(str(HEAD_STL), force="mesh", process=True)
orig_v = hd.vertices.copy()
mask = (orig_v[:,2] > 28.0) & (orig_v[:,2] < 86.0) & (np.abs(orig_v[:,1]) > 15.0) & (orig_v[:,0] < 25.5) & ~((orig_v[:,0] < -20.0) & (orig_v[:,2] < 65.0))
prot = ~mask
edges = np.vstack([hd.edges_unique, hd.edges_unique[:, ::-1]])
deg = np.maximum(np.bincount(edges[:, 0], minlength=len(orig_v)).astype(np.float64), 1.0)
def step(v, f):
    s = np.zeros_like(v); np.add.at(s, edges[:,0], v[edges[:,1]])
    nv = v + f * (s / deg[:, None] - v); nv[prot] = orig_v[prot]; return nv
v = orig_v.copy()
for _ in range(10): v = step(step(v, 0.48), -0.49)
d = v - orig_v; dn = np.linalg.norm(d, axis=1, keepdims=True)
hd.vertices = orig_v + d * np.where(dn > 0.45, 0.45 / np.maximum(dn, 1e-12), 1.0)
hd.export(str(HEAD_STL))
chk_h = trimesh.load(str(HEAD_STL), force="mesh", process=True)
print(f"  head_white_single: V={abs(chk_h.volume)/1000:.2f}cc F={len(chk_h.faces)} wt={chk_h.is_watertight}", flush=True)

# 2) Clean the 4 v123 thickened STLs via manifold3d simplify(0.015) + dust strip (<50 mm3)
print("\n=== 2) CLEAN DUST/NM ON 4 THICKENED v123 SHELLS ===", flush=True)
for nm in ["torso_torso_0_back.stl", "torso_torso_0_front.stl", "upper_arm_L_upper_arm_back.stl", "upper_arm_R_upper_arm_back.stl"]:
    p = V123 / nm
    tm = trimesh.load(str(p), force="mesh", process=True)
    me = m3d.Mesh(vert_properties=np.ascontiguousarray(tm.vertices, np.float32),
                  tri_verts=np.ascontiguousarray(tm.faces, np.uint32))
    me.merge()
    mf = m3d.Manifold(me)
    ps = [c for c in sorted(mf.decompose(), key=lambda c: -abs(c.volume())) if abs(c.volume()) >= 50.0]
    u = ps[0]
    for c in ps[1:]: u = u + c
    us = u.simplify(0.015)
    if us.status() == m3d.Error.NoError and us.volume() > 0: u = us
    om = u.to_mesh()
    vp = np.array(om.vert_properties[:, :3], float); tv = np.array(om.tri_verts, np.int64)
    vn = np.zeros_like(vp); fn = np.cross(vp[tv[:,1]]-vp[tv[:,0]], vp[tv[:,2]]-vp[tv[:,0]])
    for k in range(3): np.add.at(vn, tv[:,k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    q = np.round(vp*10000).astype(np.int64); o = np.lexsort((q[:,2],q[:,1],q[:,0]))
    dup = o[1:][np.all(q[o][1:]==q[o][:-1], axis=1)]
    if len(dup): vp[dup] -= vn[dup]*0.015
    trimesh.Trimesh(vp, tv, process=False).export(str(p))
    ck = trimesh.load(str(p), force="mesh", process=True)
    es = np.sort(ck.edges, axis=1); kk = es[:,0].astype(np.int64)*10_000_000 + es[:,1].astype(np.int64)
    _, cnt = np.unique(kk, return_counts=True)
    print(f"  {nm:34s}: V={abs(ck.volume)/1000:.2f}cc c={len(u.decompose())} oe={(cnt==1).sum()} nm={(cnt>2).sum()} wt={ck.is_watertight}", flush=True)

# 3) Rebuild all 21 plates
print("\n=== 3) REBUILDING ALL 21 BAMBU A1 PLATES (v133) ===", flush=True)
pb = subprocess.run(["python", str(D6 / "build_v2_bambu_plates.py")], capture_output=True, text=True)
print(pb.stdout, flush=True)
if pb.returncode != 0: raise RuntimeError(pb.stderr)

ps = sorted(PLATES.glob("Plate*.3mf"))
assert len(ps) == 21
for pf in ps:
    with zipfile.ZipFile(pf) as z: assert z.testzip() is None

# 4) Rebuild Master .3mf (v133)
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
    col = (pi - 1) % 5; row = (pi - 1) // 5
    ox, oy = col * 300.0, -row * 300.0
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
            pt = itr[oid].split()
            pt[9] = f"{float(pt[9]) + ox:.4f}"
            pt[10] = f"{float(pt[10]) + oy:.4f}"
            ET.SubElement(mbld, f"{{{NS_C}}}item", objectid=noid, **{f"{{{NS_P}}}UUID": str(uuid.uuid4())},
                          transform=" ".join(pt), printable="1")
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
with zipfile.ZipFile(master) as zc: assert zc.testzip() is None
print(f"MASTER v133 OK: {master.name} ({master.stat().st_size/1e6:.2f} MB, 21 plates, {nr-1} objects)", flush=True)

# 5) Slice-verify ALL 14 modified v133 plates in Bambu Studio CLI (parallel 4x)!
changed = {"Plate01","Plate06","Plate07","Plate09","Plate10","Plate11","Plate13",
           "Plate15","Plate16","Plate17","Plate18","Plate19","Plate20","Plate21"}
targets = [pf.name for pf in ps if pf.name.split("_")[0] in changed]

def run_slice(pname):
    od = OUT_CHK / pname.replace(".3mf", "")
    od.mkdir(parents=True, exist_ok=True)
    for old in od.glob("*"):
        if old.is_file(): old.unlink()
    r = subprocess.run([BAMBU, "--slice", "0", "--outputdir", str(od), str(PLATES / pname)],
                       capture_output=True, text=True, timeout=600)
    rj = od / "result.json"
    info = {"plate": pname, "rc": r.returncode, "ok": False}
    if rj.exists():
        d = json.loads(rj.read_text(encoding="utf-8"))
        info["err"] = d.get("error_string", "")
        sp = d.get("sliced_plates", [])
        if sp:
            s = sp[0]
            sec = int(round(float(s["total_predication"])))
            info.update({
                "ok": (r.returncode == 0),
                "filament_g": round(float(s["filaments"][0]["total_used_g"]), 2),
                "print_time_seconds": sec,
                "print_time_str": f"{sec//3600}h {(sec%3600)//60:02d}m {sec%60:02d}s",
                "warning_message": str(s.get("warning_message", "") or "").replace("\n", " | "),
            })
    return info

print(f"\n=== 4) BAMBU CLI SLICE CHECK ({len(targets)} modified plates) ===", flush=True)
with ThreadPoolExecutor(max_workers=4) as ex:
    res_list = list(ex.map(run_slice, targets))
for ri in res_list:
    print(f"  {ri['plate']:56s} rc={ri['rc']} ok={ri['ok']} {ri.get('filament_g','?')}g {ri.get('print_time_str','?')} warn={ri.get('warning_message','')[:70]}", flush=True)

# 6) Update V2_SLICE_RESULTS.json (21/21!)
sp_json = PLATES / "V2_SLICE_RESULTS.json"
sd = json.loads(sp_json.read_text(encoding="utf-8"))
sd["version"] = "v133"
by_plate = {r["plate"]: r for r in res_list}
for pl in sd["plates"]:
    if pl["plate"] in by_plate:
        r = by_plate[pl["plate"]]
        if r["ok"]:
            pl.update({
                "ok": True, "rc": 0, "error_string": "Success.",
                "filament_g": r["filament_g"],
                "print_time_seconds": r["print_time_seconds"],
                "print_time_str": r["print_time_str"],
                "warning_message": r["warning_message"],
                "cached": False,
            })
        else:
            pl.update({"ok": False, "rc": r["rc"], "error_string": r.get("err", "FAIL")})
sd["total_petg_g"] = round(sum(x["filament_g"] for x in sd["plates"] if x["material"] == "PETG"), 2)
sd["total_pla_g"]  = round(sum(x["filament_g"] for x in sd["plates"] if x["material"] == "PLA"), 2)
sd["total_filament_g"] = round(sd["total_petg_g"] + sd["total_pla_g"], 2)
ts = sum(x["print_time_seconds"] for x in sd["plates"])
sd["total_print_time_seconds"] = ts
sd["total_print_time_str"] = f"{ts//3600}h {(ts%3600)//60:02d}m {ts%60:02d}s"
sd["warnings_count"] = sum(1 for x in sd["plates"] if x["warning_message"])
sd["all_ok"] = all(x["ok"] for x in sd["plates"])
sp_json.write_text(json.dumps(sd, indent=2), encoding="utf-8")
print(f"\nV2_SLICE_RESULTS v133: all_ok={sd['all_ok']} | PETG={sd['total_petg_g']}g + PLA={sd['total_pla_g']}g = {sd['total_filament_g']}g | {sd['total_print_time_str']} | warns={sd['warnings_count']}", flush=True)

# 7) Keep fabrication_ready = false!
pc_json = D6 / "Q1_V2_NoBowden_Parts_Check.json"
if pc_json.exists():
    pc = json.loads(pc_json.read_text(encoding="utf-8"))
    pc["fabrication_ready"] = False
    pc["cad_version"] = "v133"
    pc["note"] = "v133 review fixes applied (37 FIX items, B-Rep spine restored, 3-pt foot/sole M3 mounts, TRUE thick torso/arm walls); pending bench DEAO/M3/insert dry-fit before RL training."
    pc_json.write_text(json.dumps(pc, indent=2), encoding="utf-8")

# 8) Refresh viewer parts_manifest.json + plate_parts/ cache!
print("\n=== 5) REFRESHING VIEWER parts_manifest.json + plate_parts/ ===", flush=True)
bm = subprocess.run(["python", r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch\build_parts_manifest.py"], capture_output=True, text=True)
print(bm.stdout, flush=True)
if bm.returncode != 0: raise RuntimeError(bm.stderr)
print(f"\nALL DONE v133 FINALIZE in {time.time()-t0:.1f}s!", flush=True)
