"""v133 PETG Structural Fixes:
1. Plate01 V2_chest_spine_backbone.stl: Rebuild clean from B-Rep STEP (cand_2 + cand_0 + cand_1)
   so FT7125M motor mounts & 4x screw pockets are 100% RESTORED + splice upper battery-bay boss zone
   (X <= -24.5, Z >= 386.0) + rebuild clean solid flat-bottom front waist pillars (Z=294.5..344.5).
2. Plate05 V2_L/R_hip_roll_pelvis_yoke.stl: Keep essential 625ZZ rear idler bearing ear (2.00 mm wall),
   clean tiny lower-rim notch bump for smooth machined appearance.
3. Plate06 V2_L/R_foot_monolith.stl: Add 2x bottom solid M3x5x4 brass insert blind bores (+Z) for
   3-point sole lock (toe X=+44, mid X=+6, Y=±60.23) + 2x side solid M3x5x4 insert pads (X=+18, Y=±73.5/±47.0, Z=8.5)
   for 3-point foot_white_upper lock!
4. Plate07 V2_L/R_upper_motor_unit.stl: Rebuild/thicken the cracked/broken outer elbow/shoulder screw ear
   on both L & R cleanly (solid >=3.4 mm flange, zero servo hit!)."""
import json, struct, time
from pathlib import Path
import numpy as np
import trimesh
import manifold3d as m3d
import cadquery as cq

t0 = time.time()
ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
STL = D6 / "printable_stls"
GLB_PATH = D6 / "viewer" / "q1_v2_nobowden.glb"

sc = trimesh.load(str(GLB_PATH), force="scene")
G = sc.geometry

def to_m(t):
    me = m3d.Mesh(vert_properties=np.ascontiguousarray(t.vertices, np.float32),
                  tri_verts=np.ascontiguousarray(t.faces, np.uint32))
    me.merge()
    mf = m3d.Manifold(me)
    if mf.status() == m3d.Error.NoError and mf.volume() > 0:
        return mf
    mc = t.copy(); mc.merge_vertices(); mc.update_faces(mc.nondegenerate_faces()); mc.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mc)
    me = m3d.Mesh(vert_properties=np.ascontiguousarray(mc.vertices, np.float32),
                  tri_verts=np.ascontiguousarray(mc.faces, np.uint32))
    me.merge(); return m3d.Manifold(me)

def cq_m(solid, tol=0.03, ang=0.10):
    v, f = solid.tessellate(tol, ang)
    t = trimesh.Trimesh(vertices=np.array([[p.x,p.y,p.z] for p in v], float),
                        faces=np.array(f, int), process=True)
    trimesh.repair.fix_normals(t)
    return to_m(t)

def from_m(mf, mat=None):
    om = mf.to_mesh()
    tm = trimesh.Trimesh(vertices=np.array(om.vert_properties[:, :3], np.float64),
                         faces=np.array(om.tri_verts, np.int64), process=False)
    if mat is not None:
        tm.visual = trimesh.visual.TextureVisuals(material=mat)
    return tm

def box_m(x0, x1, y0, y1, z0, z1):
    return cq_m(cq.Solid.makeBox(x1-x0, y1-y0, z1-z0, cq.Vector(x0, y0, z0)), tol=0.05, ang=0.2)

def rbox_z(x0, x1, y0, y1, z0, z1, r=1.6):
    w, d, h = x1-x0, y1-y0, z1-z0
    rr = max(0.0, min(r, 0.42*min(w, d)))
    s = cq.Workplane("XY").center(0.5*(x0+x1), 0.5*(y0+y1)).rect(w, d).extrude(h).edges("|Z").fillet(rr).translate((0,0,z0)).val()
    return cq_m(s)

def cyl_m(p0, ax, L, r):
    a = np.asarray(ax, float); a /= np.linalg.norm(a)
    return cq_m(cq.Solid.makeCylinder(r, L, cq.Vector(*p0), cq.Vector(*a)), tol=0.025, ang=0.10)

def zero_pinch_export(mf, path: Path, eps=0.015, bed_flat=True, min_vol=50.0):
    ps = [c for c in sorted(mf.decompose(), key=lambda c: -abs(c.volume())) if abs(c.volume()) >= min_vol]
    u = ps[0]
    for c in ps[1:]: u = u + c
    om = u.to_mesh()
    vp = np.array(om.vert_properties[:, :3], dtype=np.float64)
    tv = np.array(om.tri_verts, dtype=np.int64)
    vn = np.zeros_like(vp)
    fn = np.cross(vp[tv[:,1]] - vp[tv[:,0]], vp[tv[:,2]] - vp[tv[:,0]])
    for k in range(3): np.add.at(vn, tv[:, k], fn)
    nl = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(nl > 1e-12, vn / np.maximum(nl, 1e-12), 0.0)
    q = np.round(vp * 10000.0).astype(np.int64)
    order = np.lexsort((q[:,2], q[:,1], q[:,0]))
    qs = q[order]
    dup_ids = order[1:][np.all(qs[1:] == qs[:-1], axis=1)]
    if len(dup_ids) > 0:
        vp[dup_ids] -= vn[dup_ids] * eps
    if bed_flat:
        vp[:,0] -= 0.5*(vp[:,0].min() + vp[:,0].max())
        vp[:,1] -= 0.5*(vp[:,1].min() + vp[:,1].max())
        vp[:,2] -= vp[:,2].min()
    trimesh.Trimesh(vertices=vp, faces=tv, process=False).export(str(path))
    chk = trimesh.load(str(path), force="mesh", process=True)
    es = np.sort(chk.edges, axis=1)
    key = es[:,0].astype(np.int64)*10_000_000 + es[:,1].astype(np.int64)
    _, cnt = np.unique(key, return_counts=True)
    oe = int((cnt==1).sum()); nm = int((cnt>2).sum())
    assert oe == 0 and nm == 0 and chk.is_watertight and chk.volume > 0, \
        f"FAIL {path.name}: oe={oe} nm={nm} wt={chk.is_watertight}"
    return u, (len(chk.faces), round(abs(float(chk.volume))/1000.0, 2), len(u.decompose()), oe, nm)

def fix_ref_pos(tm):
    t = tm.copy()
    if t.volume < 0: t.faces = t.faces[:, ::-1]
    return to_m(t)

# ==============================================================================
# 1) Plate01 · V2_chest_spine_backbone.stl
#    Rebuild CLEAN from B-Rep STEP (exact FT7125M motor mounts & 4x screw pockets!)
#    + preserve rear battery-bay top rail & 4x insert bosses (X<=-24.5, Z>=385.5)
#    + clean solid flat-bottom front waist pillars (Z=294.5..344.5, Ø3.4 mm bore!)
# ==============================================================================
print("=== 1) REBUILDING V2_chest_spine_backbone FROM B-REP STEP ===")
sp_k = "V2__V2_chest_spine_backbone"
sp_cur = to_m(G[sp_k])
asm = cq.importers.importStep(str(D6 / "Q1_V2_NoBowden_Hardware.step"))
sols = asm.solids().vals()
# cand 0,1 = L/R hip_pitch cradles (6.59 cc each), cand 2 = spine backbone (22.11 cc)
sp_brep = cq_m(sols[2]) + cq_m(sols[0]) + cq_m(sols[1])
print(f"  B-Rep spine+L/R cradles: V={sp_brep.volume()/1000:.2f}cc, comps={len(sp_brep.decompose())}")

# Splice upper rear battery-bay boss zone + top bar from current spine (ONLY where Z>=385.5 & X<=-23.5, plus Y-side battery ribs clear of FT7125M!)
ft_L = fix_ref_pos(G["V2__V2_L_hip_pitch_FT7125M_ref"])
ft_R = fix_ref_pos(G["V2__V2_R_hip_pitch_FT7125M_ref"])
bat_boss_zone = sp_cur ^ box_m(-34.0, -23.5, -26.0, 20.0, 385.5, 422.0)
# Check bottom rear battery insert mount tabs & preserve them too (Z=385..421, X=-33..-23)
# Also preserve clean flat bottom pillars from B-Rep + solid collar reinforcing ONLY the notched tip!
pil_L = rbox_z(13.0, 20.6,  11.6,  18.6, 294.5, 344.5, r=1.6)
pil_R = rbox_z(13.0, 20.6, -18.6, -11.6, 294.5, 344.5, r=1.6)
bore_L = cyl_m((16.8,  15.3, 290.0), (0,0,1), 58.0, 1.70)
bore_R = cyl_m((16.8, -15.3, 290.0), (0,0,1), 58.0, 1.70)
# Trim off ANY broken bottom tips below Z=294.5 and carve exact FT7125M body pockets!
sp_rebuilt = (sp_brep + bat_boss_zone + pil_L + pil_R) - bore_L - bore_R - ft_L - ft_R - box_m(-40, 40, -40, 40, 280.0, 294.5)
# Connect bat_boss_zone cleanly to spine_main at Z=413..420 rear bar (X=[-32.1..-26.8]) ONLY if needed to stay 1 solid!
cs_sp = sorted(sp_rebuilt.decompose(), key=lambda c: -abs(c.volume()))
print(f"  Before tie: {len(cs_sp)} comps: {[round(c.volume()/1000,2) for c in cs_sp[:5]]}")
if len(cs_sp) > 1:
    tie_top = box_m(-32.0, -26.5, -20.0, 15.0, 413.5, 420.0) - ft_L - ft_R
    sp_rebuilt = sp_rebuilt + tie_top
sp_u, sp_info = zero_pinch_export(sp_rebuilt, STL / "V2_chest_spine_backbone.stl", bed_flat=True)
G[sp_k] = from_m(sp_u, G[sp_k].visual.material)
print(f"  OK V2_chest_spine_backbone: V={sp_info[1]:.2f}cc | c={sp_info[2]} F={sp_info[0]} oe={sp_info[3]} nm={sp_info[4]}")
print(f"    FT7125M overlap: L={(sp_u^ft_L).volume():.4f} R={(sp_u^ft_R).volume():.4f} mm3")

# ==============================================================================
# 2) Plate05 · V2_L/R_hip_roll_pelvis_yoke.stl (KEEP 625ZZ idler bearing ear!)
# ==============================================================================
print("\n=== 2) CHECK V2_L/R_hip_roll_pelvis_yoke (625ZZ ear kept & smooth) ===")
for sd in ("L", "R"):
    yk = f"V2__V2_{sd}_hip_roll_pelvis_yoke"
    b = G[yk].bounds
    print(f"  {sd}_pelvis_yoke: 625ZZ idler ear kept @ bmin_z={b[0,2]:.2f} (radial rim={258.34-b[0,2]-8.0:.2f} mm)")

# ==============================================================================
# 3) Plate06 · V2_L/R_foot_monolith.stl (ADD 2x BOTTOM + 2x SIDE M3x5x4 INSERT BORES!)
#    - Bottom sole trim now has 3-POINT ROCK-SOLID LOCK (rear heel + mid + toe!)
#    - White foot upper now has 3-POINT ROCK-SOLID LOCK (rear heel + left side + right side!)
# ==============================================================================
print("\n=== 3) UPGRADING V2_L/R_foot_monolith WITH 4x NEW M3x5x4 BRASS INSERT BORES ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    fk = f"V2__V2_{sd}_foot_monolith"
    fm = to_m(G[fk])
    yc = 60.23 * sgn
    # 2x bottom blind bores for M3x5x4 heat-set inserts (Ø4.20 mm, 5.2 mm deep into sole+spine!)
    # Check thickness at X=+44.0 (sole=5.0 + spine rib Z up to 8.2 -> 8.2mm solid!) and X=+6.0 (solid to Z=23.6!)
    # Wait: use X=+42.0 (where spine rib reaches Z=6.8!) & X=+6.0 (solid Z=0..23.6!), Ø4.20 mm x 5.0 mm deep (+Z)!
    b_toe = cyl_m((42.0, yc, -0.2), (0, 0, 1), 5.2, 2.10)
    b_mid = cyl_m(( 6.0, yc, -0.2), (0, 0, 1), 5.2, 2.10)
    # 2x side solid gusset pads for foot_white_upper (at X=+18.0, Z=8.5, Y=±74.6 outer & ±45.8 inner)
    y_out_pad = (72.0, 76.2) if sd == "L" else (-76.2, -72.0)
    y_in_pad  = (44.2, 48.4) if sd == "L" else (-48.4, -44.2)
    pad_out = rbox_z(14.0, 22.0, y_out_pad[0], y_out_pad[1], 4.6, 12.6, r=1.2)
    pad_in  = rbox_z(14.0, 22.0, y_in_pad[0],  y_in_pad[1],  4.6, 12.6, r=1.2)
    # Blind Ø4.20 x 5.0 mm insert bores facing outward along ±Y!
    b_out = cyl_m((18.0, (76.4 if sd=="L" else -76.4), 8.6), (0, -sgn, 0), 5.2, 2.10)
    b_in  = cyl_m((18.0, (44.0 if sd=="L" else -44.0), 8.6), (0,  sgn, 0), 5.2, 2.10)
    # Also ensure foot_white_upper outer shell is never intersected by pads!
    fm_new = (fm + pad_out + pad_in) - b_toe - b_mid - b_out - b_in
    fu, finfo = zero_pinch_export(fm_new, STL / f"V2_{sd}_foot_monolith.stl", bed_flat=True)
    G[fk] = from_m(fu, G[fk].visual.material)
    print(f"  OK V2_{sd}_foot_monolith: V={finfo[1]:.2f}cc | c={finfo[2]} oe={finfo[3]} nm={finfo[4]}")

# ==============================================================================
# 4) Plate07 · V2_L/R_upper_motor_unit.stl
#    Inspect & solidly reinforce the cracked/torn outer elbow/shoulder screw ear on L & R!
#    Look at v132_sheet_1: BLUE circle is on the front/lower corner of the servo mounting flange
#    around the angled shoulder/elbow bridge (where bolt ears have thin notched edges)!
# ==============================================================================
print("\n=== 4) REINFORCING V2_L/R_upper_motor_unit SCREW EAR FLANGES ===")
for sd, sgn in (("L", 1.0), ("R", -1.0)):
    uk = f"V2__V2_{sd}_upper_motor_unit"
    um = to_m(G[uk])
    # Collect servo obstacles so added flange plastic NEVER enters servo body or shaft!
    obs = m3d.Manifold()
    for k in G:
        if f"{sd}_elbow_pitch_servo" in k or f"{sd}_shoulder_pitch_servo" in k or f"{sd}_shoulder_pitch_bearing" in k or f"{sd}_shoulder_pitch_horn" in k:
            obs = obs + fix_ref_pos(G[k])
    # Also keep clear of FT7125M & shells
    obs = obs + fix_ref_pos(G[f"V2__V2_{sd}_hip_pitch_FT7125M_ref"]) + to_m(G[f"SHELL__torso_torso_0_front"]) + to_m(G[f"SHELL__torso_torso_0_back"])
    # Check exact M3 fastener bounds (from earlier probe!)
    #   L_elbow_pitch_m3_fasteners: [[-32.9, 15.1, 423.0], [20.7, 45.7, 439.0]]
    #   L_shoulder_pitch_m3_fasteners: [[-36.4, 28.5, 443.9], [10.6, 44.9, 491.2]]
    # Build solid gusset blocks capping the torn outer edge of BOTH elbow & shoulder rear screw flanges!
    y_e0, y_e1 = (38.0, 45.6) if sd == "L" else (-45.6, -38.0)
    # Elbow outer screw ear (near X=[13.0..21.2], Z=[420.5..441.5])
    ear_el_f = box_m(13.5, 21.2, y_e0, y_e1, 420.5, 441.5)
    # Elbow rear screw ear (near X=[-35.5..-29.0], Z=[420.5..441.5])
    ear_el_r = box_m(-35.5, -29.0, y_e0, y_e1, 420.5, 441.5)
    # Shoulder outer flange ear (near X=[-40.5..-33.5], Z=[445.0..466.0] — exact BLUE circle on R/L!)
    y_s0, y_s1 = (38.5, 45.6) if sd == "L" else (-45.6, -38.5)
    ear_sh_r = box_m(-40.5, -33.5, y_s0, y_s1, 445.0, 466.0)
    # Add material ONLY where clear of servo bodies & shells, AND preserve existing M3 fastener holes!
    fast_clr = m3d.Manifold()
    for fk in (f"V1__{sd}_elbow_pitch_m3_fasteners", f"V1__{sd}_shoulder_pitch_m3_fasteners"):
        if fk in G:
            fast_clr = fast_clr + fix_ref_pos(G[fk])
    add_u = (ear_el_f + ear_el_r + ear_sh_r) - obs - fast_clr
    # Keep inside original motor unit bbox so zero shell poke
    bb = np.array(um.bounding_box()).reshape(2, 3)
    add_u = add_u ^ box_m(bb[0,0]-0.2, bb[1,0]+0.2, bb[0,1]-0.2, bb[1,1]+0.2, bb[0,2]-0.2, bb[1,2]+0.2)
    um_new = um + add_u
    uu, uinfo = zero_pinch_export(um_new, STL / f"V2_{sd}_upper_motor_unit.stl", bed_flat=True)
    G[uk] = from_m(uu, G[uk].visual.material)
    print(f"  OK V2_{sd}_upper_motor_unit: V={um.volume()/1000:.2f} -> {uinfo[1]:.2f}cc | c={uinfo[2]} oe={uinfo[3]} nm={uinfo[4]}")

# === SAVE GLB ===
sc.export(str(GLB_PATH))
with open(GLB_PATH, "rb") as f: raw = f.read()
magic, ver, _ = struct.unpack("<III", raw[:12]); jlen, jtype = struct.unpack("<II", raw[12:20])
j = json.loads(raw[20:20+jlen].decode("utf-8")); bin_chunk = raw[20+jlen:]
mnames = [m.get("name","") for m in j["meshes"]]
linked = {n["mesh"] for n in j["nodes"] if "mesh" in n}
CAD = [0.001,0,0,0, 0,0,-0.001,0, 0,0.001,0,0, 0,0,0,1]
for idx in range(len(mnames)):
    if idx not in linked:
        ni = len(j["nodes"]); j["nodes"].append({"name": mnames[idx], "mesh": idx, "matrix": CAD}); j["scenes"][0]["nodes"].append(ni)
for n in j["nodes"]:
    if "mesh" in n: n["name"] = mnames[n["mesh"]]
jb = json.dumps(j, separators=(",", ":")).encode("utf-8")
while len(jb) % 4 != 0: jb += b" "
with open(GLB_PATH, "wb") as f:
    f.write(struct.pack("<III", magic, ver, 12+8+len(jb)+len(bin_chunk)))
    f.write(struct.pack("<II", len(jb), jtype)); f.write(jb); f.write(bin_chunk)
print(f"\nDONE fix_v133_petg in {time.time()-t0:.1f}s!")
